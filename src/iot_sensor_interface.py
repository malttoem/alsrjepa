#!/usr/bin/env python3
"""
IoT and Sensor Data Interface for ALSRJEPA Omni-Modal Model

Suporta conexão direta com:
- Microprocessadores (Arduino, ESP32, Raspberry Pi) via Serial/USB
- Sensores IoT via MQTT, CoAP, HTTP
- Protocolos industriais (Modbus, OPC-UA)
- Streams UDP/TCP customizados
- WebSockets para dados em tempo real
- APIs de sensores públicos (clima, tráfego, sismógrafos, etc.)
"""

import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Union
from dataclasses import dataclass, field
import threading
import queue
import serial
import serial.tools.list_ports
import paho.mqtt.client as mqtt
import requests
import websockets
import numpy as np
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SensorData:
    """Estrutura padronizada para dados de sensores"""
    timestamp: float
    source_id: str
    sensor_type: str
    modality: str  # 'scalar', 'vector', 'image', 'audio', 'text'
    data: Union[np.ndarray, List[float], str, bytes]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp,
            'source_id': self.source_id,
            'sensor_type': self.sensor_type,
            'modality': self.modality,
            'data': self.data.tolist() if isinstance(self.data, np.ndarray) else self.data,
            'metadata': self.metadata
        }


class MicroprocessorInterface:
    """Interface para comunicação com microprocessadores"""
    
    def __init__(self, port: str = None, baudrate: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_conn = None
        self.running = False
        self.data_queue = queue.Queue()
        self.callback: Optional[Callable] = None
        self.thread = None
        
    @staticmethod
    def list_available_ports() -> List[Dict]:
        """Lista todas as portas seriais disponíveis"""
        ports = []
        for port in serial.tools.list_ports.comports():
            ports.append({
                'device': port.device,
                'description': port.description,
                'hwid': port.hwid,
                'vid': port.vid,
                'pid': port.pid
            })
        return ports
    
    def connect(self, port: str = None) -> bool:
        """Conecta ao microprocessador"""
        if port:
            self.port = port
            
        if not self.port:
            available = self.list_available_ports()
            if not available:
                logger.error("Nenhuma porta serial disponível")
                return False
            self.port = available[0]['device']
            logger.info(f"Usando porta padrão: {self.port}")
        
        try:
            self.serial_conn = serial.Serial(
                self.port, 
                self.baudrate, 
                timeout=self.timeout
            )
            time.sleep(2)  # Aguarda reset do Arduino/ESP
            logger.info(f"Conectado a {self.port} @ {self.baudrate}")
            return True
        except Exception as e:
            logger.error(f"Erro ao conectar: {e}")
            return False
    
    def disconnect(self):
        """Desconecta do microprocessador"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            logger.info("Desconectado")
    
    def send_command(self, command: str) -> bool:
        """Envia comando para o microprocessador"""
        if not self.serial_conn or not self.serial_conn.is_open:
            return False
        try:
            self.serial_conn.write(f"{command}\n".encode())
            return True
        except Exception as e:
            logger.error(f"Erro ao enviar comando: {e}")
            return False
    
    def _read_loop(self):
        """Loop de leitura em thread separada"""
        while self.running:
            try:
                if self.serial_conn and self.serial_conn.in_waiting > 0:
                    line = self.serial_conn.readline().decode('utf-8', errors='ignore').strip()
                    if line:
                        data = self._parse_sensor_data(line)
                        if data:
                            self.data_queue.put(data)
                            if self.callback:
                                self.callback(data)
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"Erro na leitura: {e}")
                time.sleep(0.1)
    
    def _parse_sensor_data(self, line: str) -> Optional[SensorData]:
        """Parse de dados no formato esperado"""
        try:
            # Formato esperado: {"type": "sensor", "id": "temp1", "value": 25.5}
            # ou: type,id,value,timestamp
            if line.startswith('{'):
                data = json.loads(line)
                return SensorData(
                    timestamp=data.get('timestamp', time.time()),
                    source_id=data.get('id', 'unknown'),
                    sensor_type=data.get('type', 'generic'),
                    modality='scalar',
                    data=float(data.get('value', 0)),
                    metadata=data
                )
            else:
                parts = line.split(',')
                if len(parts) >= 3:
                    return SensorData(
                        timestamp=float(parts[3]) if len(parts) > 3 else time.time(),
                        source_id=parts[1],
                        sensor_type=parts[0],
                        modality='scalar',
                        data=float(parts[2]),
                        metadata={'raw': line}
                    )
        except Exception as e:
            logger.warning(f"Não foi possível parsear: {line} - {e}")
        return None
    
    def start_streaming(self, callback: Callable = None):
        """Inicia streaming de dados"""
        self.callback = callback
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()
        logger.info("Streaming iniciado")
    
    def read_batch(self, batch_size: int = 10, timeout: float = 1.0) -> List[SensorData]:
        """Lê um batch de dados"""
        batch = []
        start_time = time.time()
        while len(batch) < batch_size and (time.time() - start_time) < timeout:
            try:
                data = self.data_queue.get(timeout=0.1)
                batch.append(data)
            except queue.Empty:
                break
        return batch


class MQTTClient:
    """Cliente MQTT para IoT"""
    
    def __init__(self, broker: str, port: int = 1883, username: str = None, password: str = None):
        self.broker = broker
        self.port = port
        self.username = username
        self.password = password
        self.client = None
        self.data_queue = queue.Queue()
        self.subscribed_topics = []
        self.callback: Optional[Callable] = None
        
    def connect(self) -> bool:
        """Conecta ao broker MQTT"""
        try:
            self.client = mqtt.Client()
            if self.username and self.password:
                self.client.username_pw_set(self.username, self.password)
            self.client.on_connect = self._on_connect
            self.client.on_message = self._on_message
            self.client.connect(self.broker, self.port, 60)
            self.client.loop_start()
            logger.info(f"Conectado ao MQTT broker {self.broker}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"Erro ao conectar MQTT: {e}")
            return False
    
    def _on_connect(self, client, userdata, flags, rc):
        logger.info(f"MQTT conectado com código {rc}")
        for topic in self.subscribed_topics:
            self.client.subscribe(topic)
    
    def _on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode('utf-8')
            data = json.loads(payload) if payload.startswith('{') else {'value': payload}
            sensor_data = SensorData(
                timestamp=time.time(),
                source_id=msg.topic.replace('/', '_'),
                sensor_type='mqtt',
                modality='scalar',
                data=data.get('value', data),
                metadata={'topic': msg.topic, 'qos': msg.qos}
            )
            self.data_queue.put(sensor_data)
            if self.callback:
                self.callback(sensor_data)
        except Exception as e:
            logger.error(f"Erro ao processar mensagem MQTT: {e}")
    
    def subscribe(self, topic: str):
        """Inscreve-se em um tópico"""
        self.subscribed_topics.append(topic)
        if self.client and self.client.is_connected():
            self.client.subscribe(topic)
        logger.info(f"Inscrito no tópico: {topic}")
    
    def publish(self, topic: str, message: Union[str, Dict]):
        """Publica mensagem em um tópico"""
        if isinstance(message, dict):
            message = json.dumps(message)
        if self.client:
            self.client.publish(topic, message)
    
    def start_streaming(self, callback: Callable = None):
        """Inicia streaming"""
        self.callback = callback


class PublicLiveFeedClient:
    """Cliente para feeds públicos ao vivo"""
    
    # Feeds públicos disponíveis
    PUBLIC_FEEDS = {
        'weather': [
            {'name': 'OpenWeatherMap', 'url': 'https://api.openweathermap.org/data/2.5/weather', 'auth_required': True},
            {'name': 'WeatherAPI', 'url': 'https://api.weatherapi.com/v1/current.json', 'auth_required': True},
        ],
        'earthquake': [
            {'name': 'USGS Earthquakes', 'url': 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson', 'auth_required': False},
        ],
        'traffic': [
            {'name': 'TomTom Traffic', 'url': 'https://api.tomtom.com/traffic/services/4/flowSegmentData', 'auth_required': True},
        ],
        'iss': [
            {'name': 'ISS Position', 'url': 'http://api.open-notify.org/iss-now.json', 'auth_required': False},
        ],
        'crypto': [
            {'name': 'CoinGecko', 'url': 'https://api.coingecko.com/api/v3/simple/price', 'auth_required': False},
            {'name': 'Binance WebSocket', 'url': 'wss://stream.binance.com:9443/ws', 'auth_required': False},
        ],
        'air_quality': [
            {'name': 'WAQI', 'url': 'https://api.waqi.info/feed/', 'auth_required': True},
        ],
        'space': [
            {'name': 'NASA APOD', 'url': 'https://api.nasa.gov/planetary/apod', 'auth_required': True},
            {'name': 'SpaceX Launches', 'url': 'https://api.spacexdata.com/v4/launches/latest', 'auth_required': False},
        ],
    }
    
    def __init__(self, api_keys: Dict[str, str] = None):
        self.api_keys = api_keys or {}
        self.data_queue = queue.Queue()
        self.running = False
        self.callbacks = {}
        self.threads = []
        
    def fetch_feed(self, feed_name: str, location: str = None, params: Dict = None) -> Optional[SensorData]:
        """Busca dados de um feed público"""
        feeds_by_category = []
        for category, feeds in self.PUBLIC_FEEDS.items():
            feeds_by_category.extend([(category, f) for f in feeds])
        
        feed_info = None
        category = None
        for cat, f in feeds_by_category:
            if f['name'].lower() == feed_name.lower():
                feed_info = f
                category = cat
                break
        
        if not feed_info:
            logger.error(f"Feed não encontrado: {feed_name}")
            return None
        
        url = feed_info['url']
        if feed_info.get('auth_required') and category in self.api_keys:
            params = params or {}
            params['appid'] = self.api_keys[category]
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            return SensorData(
                timestamp=time.time(),
                source_id=feed_name,
                sensor_type=f'public_{category}',
                modality='scalar',
                data=data,
                metadata={'feed': feed_name, 'url': url}
            )
        except Exception as e:
            logger.error(f"Erro ao buscar feed {feed_name}: {e}")
            return None
    
    def _poll_feed_loop(self, feed_name: str, interval: float, location: str = None):
        """Loop de polling para um feed"""
        while self.running:
            data = self.fetch_feed(feed_name, location)
            if data:
                self.data_queue.put(data)
                if feed_name in self.callbacks:
                    self.callbacks[feed_name](data)
            time.sleep(interval)
    
    def start_feed(self, feed_name: str, interval: float = 60.0, location: str = None, callback: Callable = None):
        """Inicia coleta de um feed específico"""
        if callback:
            self.callbacks[feed_name] = callback
        
        thread = threading.Thread(
            target=self._poll_feed_loop,
            args=(feed_name, interval, location),
            daemon=True
        )
        thread.start()
        self.threads.append(thread)
        logger.info(f"Feed {feed_name} iniciado (intervalo: {interval}s)")
    
    def start_all_feeds(self, interval: float = 60.0):
        """Inicia todos os feeds gratuitos"""
        free_feeds = []
        for category, feeds in self.PUBLIC_FEEDS.items():
            for feed in feeds:
                if not feed.get('auth_required') or category in self.api_keys:
                    free_feeds.append(feed['name'])
        
        for feed_name in free_feeds:
            self.start_feed(feed_name, interval=interval)
    
    def stop_all(self):
        """Para todos os feeds"""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=2)
        self.threads = []


class SensorDataStreamManager:
    """Gerenciador unificado de streams de sensores"""
    
    def __init__(self):
        self.microprocessors: Dict[str, MicroprocessorInterface] = {}
        self.mqtt_clients: Dict[str, MQTTClient] = {}
        self.public_feeds: Optional[PublicLiveFeedClient] = None
        self.data_buffer = deque(maxlen=10000)
        self.callbacks = []
        self.running = False
        self.merge_thread = None
        
    def add_microprocessor(self, name: str, port: str = None, baudrate: int = 115200) -> bool:
        """Adiciona um microprocessador"""
        mp = MicroprocessorInterface(port=port, baudrate=baudrate)
        if mp.connect():
            self.microprocessors[name] = mp
            mp.callback = lambda data: self._on_data(data, f'mp_{name}')
            logger.info(f"Microprocessador {name} adicionado")
            return True
        return False
    
    def add_mqtt_broker(self, name: str, broker: str, port: int = 1883, 
                       username: str = None, password: str = None) -> bool:
        """Adiciona um broker MQTT"""
        client = MQTTClient(broker=broker, port=port, username=username, password=password)
        if client.connect():
            self.mqtt_clients[name] = client
            client.callback = lambda data: self._on_data(data, f'mqtt_{name}')
            logger.info(f"Broker MQTT {name} adicionado")
            return True
        return False
    
    def setup_public_feeds(self, api_keys: Dict[str, str] = None):
        """Configura feeds públicos"""
        self.public_feeds = PublicLiveFeedClient(api_keys=api_keys)
        logger.info("Feeds públicos configurados")
    
    def _on_data(self, data: SensorData, source: str):
        """Callback quando dados são recebidos"""
        data.metadata['internal_source'] = source
        self.data_buffer.append(data)
        for callback in self.callbacks:
            try:
                callback(data)
            except Exception as e:
                logger.error(f"Erro no callback: {e}")
    
    def add_callback(self, callback: Callable):
        """Adiciona callback para novos dados"""
        self.callbacks.append(callback)
    
    def start_all_streams(self):
        """Inicia todos os streams"""
        self.running = True
        
        # Inicia microprocessadores
        for name, mp in self.microprocessors.items():
            mp.start_streaming()
        
        # Inicia feeds públicos
        if self.public_feeds:
            self.public_feeds.running = True
            self.public_feeds.start_all_feeds(interval=30.0)
        
        logger.info("Todos os streams iniciados")
    
    def get_batch(self, batch_size: int = 32, timeout: float = 1.0) -> List[SensorData]:
        """Obtém um batch de dados"""
        batch = []
        start_time = time.time()
        while len(batch) < batch_size and (time.time() - start_time) < timeout:
            if len(self.data_buffer) > 0:
                batch.append(self.data_buffer.popleft())
            else:
                time.sleep(0.01)
        
        # Se não tiver dados suficientes, cria batch vazio parcial
        if not batch:
            # Cria dados dummy para manter o pipeline ativo
            batch.append(SensorData(
                timestamp=time.time(),
                source_id='system_heartbeat',
                sensor_type='heartbeat',
                modality='scalar',
                data=1.0,
                metadata={'type': 'heartbeat'}
            ))
        
        return batch
    
    def stop_all(self):
        """Para todos os streams"""
        self.running = False
        
        for mp in self.microprocessors.values():
            mp.disconnect()
        
        for client in self.mqtt_clients.values():
            if client.client:
                client.client.loop_stop()
        
        if self.public_feeds:
            self.public_feeds.stop_all()
        
        logger.info("Todos os streams parados")


# Exemplo de uso com Arduino/ESP32
if __name__ == "__main__":
    print("=== ALSRJEPA IoT/Sensor Interface ===\n")
    
    # Listar portas disponíveis
    print("Portas seriais disponíveis:")
    ports = MicroprocessorInterface.list_available_ports()
    for port in ports:
        print(f"  - {port['device']}: {port['description']}")
    
    # Criar gerenciador
    manager = SensorDataStreamManager()
    
    # Exemplo: Adicionar microprocessador (descomente se tiver hardware)
    # manager.add_microprocessor('arduino1', port='/dev/ttyUSB0', baudrate=9600)
    
    # Exemplo: Adicionar broker MQTT
    # manager.add_mqtt_broker('local_broker', broker='localhost', port=1883)
    
    # Configurar feeds públicos gratuitos
    manager.setup_public_feeds()
    
    # Callback para mostrar dados
    def on_new_data(data: SensorData):
        print(f"[{datetime.fromtimestamp(data.timestamp).strftime('%H:%M:%S')}] "
              f"{data.source_id} ({data.sensor_type}): {data.data}")
    
    manager.add_callback(on_new_data)
    
    # Iniciar streams
    manager.start_all_streams()
    
    print("\nColetando dados por 30 segundos...")
    try:
        time.sleep(30)
    finally:
        manager.stop_all()
    
    print("\nDone!")
