#!/usr/bin/env python3
"""
Real-Time Streaming Data Loader - ALSRJEPA
Suporte a feeds em tempo real, livestream, webcams, microfones, APIs, etc.
Para treinamento e inferência online com dados streaming
"""

import os
import sys
import json
import time
import queue
import threading
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, AsyncGenerator, Generator
import logging
from datetime import datetime
from collections import deque
import base64

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import numpy as np
    from PIL import Image
    import cv2
    import librosa
    import pyaudio
    import websockets
    import aiohttp
    HAS_STREAMING = True
except ImportError as e:
    HAS_STREAMING = False
    logger.warning(f"Streaming libraries not fully available: {e}")


class RealTimeStreamLoader:
    """Carregador de dados em tempo real para múltiplas fontes"""
    
    def __init__(self, 
                 buffer_size: int = 1000,
                 batch_size: int = 32,
                 modalities: List[str] = None):
        
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.modalities = modalities or ["text", "image", "audio", "video", "tabular"]
        
        # Buffers por modalidade
        self.buffers = {mod: deque(maxlen=buffer_size) for mod in self.modalities}
        self.locks = {mod: threading.Lock() for mod in self.modalities}
        
        # Status
        self.active_sources = {}
        self.is_running = False
        self.stats = {
            "samples_received": 0,
            "batches_created": 0,
            "errors": 0
        }
    
    def start(self):
        """Inicia o loader"""
        self.is_running = True
        logger.info("Real-time stream loader started")
    
    def stop(self):
        """Para o loader"""
        self.is_running = False
        for source_name in list(self.active_sources.keys()):
            self.remove_source(source_name)
        logger.info("Real-time stream loader stopped")
    
    def add_webcam_source(self, source_id: int = 0, fps: float = 30.0):
        """Adiciona webcam como fonte de vídeo"""
        try:
            cap = cv2.VideoCapture(source_id)
            if not cap.isOpened():
                raise ValueError(f"Cannot open webcam {source_id}")
            
            def capture_loop():
                frame_interval = 1.0 / fps
                last_frame_time = 0
                
                while self.is_running:
                    current_time = time.time()
                    if current_time - last_frame_time >= frame_interval:
                        ret, frame = cap.read()
                        if ret:
                            # Process frame
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            frame_resized = cv2.resize(frame_rgb, (224, 224))
                            frame_normalized = frame_resized.astype(np.float32) / 255.0
                            
                            # Add to buffer
                            with self.locks["video"]:
                                self.buffers["video"].append({
                                    "data": frame_normalized,
                                    "timestamp": datetime.now().isoformat(),
                                    "source": f"webcam_{source_id}",
                                    "modality": "video"
                                })
                                self.stats["samples_received"] += 1
                        
                        last_frame_time = current_time
                    else:
                        time.sleep(0.001)
            
            thread = threading.Thread(target=capture_loop, daemon=True)
            thread.start()
            self.active_sources[f"webcam_{source_id}"] = {"type": "webcam", "thread": thread}
            
            logger.info(f"Added webcam source: {source_id}")
            
        except Exception as e:
            logger.error(f"Failed to add webcam source: {e}")
            self.stats["errors"] += 1
    
    def add_microphone_source(self, device_id: int = None, sample_rate: int = 16000, chunk_size: int = 1024):
        """Adiciona microfone como fonte de áudio"""
        try:
            if not HAS_STREAMING:
                raise ImportError("PyAudio not available")
            
            p = pyaudio.PyAudio()
            
            # Find device
            if device_id is None:
                device_id = p.get_default_input_device_info()["index"]
            
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=sample_rate,
                input=True,
                input_device_index=device_id,
                frames_per_buffer=chunk_size
            )
            
            def audio_loop():
                while self.is_running:
                    try:
                        data = stream.read(chunk_size, exception_on_overflow=False)
                        audio_array = np.frombuffer(data, dtype=np.float32)
                        
                        # Extract features
                        mfcc = librosa.feature.mfcc(y=audio_array, sr=sample_rate, n_mfcc=40)
                        
                        with self.locks["audio"]:
                            self.buffers["audio"].append({
                                "data": mfcc,
                                "raw": audio_array,
                                "timestamp": datetime.now().isoformat(),
                                "source": f"mic_{device_id}",
                                "modality": "audio"
                            })
                            self.stats["samples_received"] += 1
                    
                    except Exception as e:
                        logger.error(f"Audio capture error: {e}")
                        time.sleep(0.1)
            
            thread = threading.Thread(target=audio_loop, daemon=True)
            thread.start()
            self.active_sources[f"mic_{device_id}"] = {"type": "microphone", "thread": thread}
            
            logger.info(f"Added microphone source: {device_id}")
            
        except Exception as e:
            logger.error(f"Failed to add microphone source: {e}")
            self.stats["errors"] += 1
    
    def add_screen_capture_source(self, monitor: int = 0, fps: float = 10.0):
        """Adiciona captura de tela como fonte de vídeo"""
        try:
            import mss
            import mss.tools
            
            def screen_loop():
                frame_interval = 1.0 / fps
                
                with mss.mss() as sct:
                    monitor = sct.monitors[monitor] if monitor < len(sct.monitors) else sct.monitors[1]
                    last_frame_time = 0
                    
                    while self.is_running:
                        current_time = time.time()
                        if current_time - last_frame_time >= frame_interval:
                            # Capture screen
                            img = sct.grab(monitor)
                            frame = np.array(img)
                            frame_resized = cv2.resize(frame, (224, 224))
                            frame_normalized = frame_resized.astype(np.float32) / 255.0
                            
                            with self.locks["video"]:
                                self.buffers["video"].append({
                                    "data": frame_normalized,
                                    "timestamp": datetime.now().isoformat(),
                                    "source": f"screen_{monitor}",
                                    "modality": "video"
                                })
                                self.stats["samples_received"] += 1
                            
                            last_frame_time = current_time
                        else:
                            time.sleep(0.01)
            
            thread = threading.Thread(target=screen_loop, daemon=True)
            thread.start()
            self.active_sources[f"screen_{monitor}"] = {"type": "screen", "thread": thread}
            
            logger.info(f"Added screen capture source: monitor {monitor}")
            
        except ImportError:
            logger.warning("mss library not available for screen capture")
            self.stats["errors"] += 1
        except Exception as e:
            logger.error(f"Failed to add screen capture: {e}")
            self.stats["errors"] += 1
    
    async def add_websocket_source(self, url: str, modality: str = "text"):
        """Adiciona fonte WebSocket para dados em tempo real"""
        try:
            async with websockets.connect(url) as ws:
                while self.is_running:
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        
                        # Parse message
                        try:
                            data = json.loads(message)
                        except:
                            data = {"raw": message}
                        
                        with self.locks[modality]:
                            self.buffers[modality].append({
                                "data": data,
                                "timestamp": datetime.now().isoformat(),
                                "source": f"ws_{url}",
                                "modality": modality
                            })
                            self.stats["samples_received"] += 1
                    
                    except asyncio.TimeoutError:
                        continue
                    except Exception as e:
                        logger.error(f"WebSocket error: {e}")
                        break
        
        except Exception as e:
            logger.error(f"Failed to connect to WebSocket {url}: {e}")
            self.stats["errors"] += 1
    
    async def add_http_stream_source(self, url: str, modality: str = "text", poll_interval: float = 1.0):
        """Adiciona fonte HTTP polling/streaming"""
        try:
            async with aiohttp.ClientSession() as session:
                while self.is_running:
                    try:
                        async with session.get(url) as response:
                            if response.status == 200:
                                data = await response.json()
                                
                                with self.locks[modality]:
                                    self.buffers[modality].append({
                                        "data": data,
                                        "timestamp": datetime.now().isoformat(),
                                        "source": f"http_{url}",
                                        "modality": modality
                                    })
                                    self.stats["samples_received"] += 1
                    
                    except Exception as e:
                        logger.error(f"HTTP stream error: {e}")
                    
                    await asyncio.sleep(poll_interval)
        
        except Exception as e:
            logger.error(f"Failed to add HTTP stream {url}: {e}")
            self.stats["errors"] += 1
    
    def add_file_watch_source(self, directory: str, modality: str = "text", patterns: List[str] = None):
        """Monitora diretório por novos arquivos"""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
            
            patterns = patterns or ["*.txt", "*.json", "*.csv", "*.png", "*.jpg", "*.mp3", "*.wav"]
            
            class FileHandler(FileSystemEventHandler):
                def __init__(self, loader, modality):
                    self.loader = loader
                    self.modality = modality
                
                def on_created(self, event):
                    if not event.is_directory:
                        file_path = event.src_path
                        if any(file_path.endswith(p) for p in patterns):
                            try:
                                # Read file based on type
                                if file_path.endswith('.txt') or file_path.endswith('.json'):
                                    with open(file_path, 'r') as f:
                                        data = f.read()
                                elif file_path.endswith('.csv'):
                                    import pandas as pd
                                    data = pd.read_csv(file_path).to_dict('records')
                                else:
                                    data = {"file": file_path}
                                
                                with self.loader.locks[self.modality]:
                                    self.loader.buffers[self.modality].append({
                                        "data": data,
                                        "timestamp": datetime.now().isoformat(),
                                        "source": f"file_{file_path}",
                                        "modality": self.modality,
                                        "file_path": file_path
                                    })
                                    self.loader.stats["samples_received"] += 1
                            
                            except Exception as e:
                                logger.error(f"Error reading file {file_path}: {e}")
            
            observer = Observer()
            handler = FileHandler(self, modality)
            observer.schedule(handler, directory, recursive=False)
            observer.start()
            
            self.active_sources[f"filewatch_{directory}"] = {
                "type": "file_watch", 
                "observer": observer
            }
            
            logger.info(f"Added file watch source: {directory}")
            
        except ImportError:
            logger.warning("watchdog library not available for file watching")
            self.stats["errors"] += 1
        except Exception as e:
            logger.error(f"Failed to add file watch: {e}")
            self.stats["errors"] += 1
    
    def get_batch(self, modality: str = None) -> Optional[Dict]:
        """Obtém um batch de dados do buffer"""
        if modality:
            modalities = [modality]
        else:
            modalities = self.modalities
        
        batch = {}
        for mod in modalities:
            with self.locks[mod]:
                if len(self.buffers[mod]) >= self.batch_size:
                    samples = [self.buffers[mod].popleft() for _ in range(self.batch_size)]
                    batch[mod] = {
                        "data": np.array([s["data"] for s in samples]),
                        "metadata": [s.get("metadata", {}) for s in samples],
                        "timestamps": [s["timestamp"] for s in samples],
                        "sources": [s["source"] for s in samples]
                    }
                    self.stats["batches_created"] += 1
        
        return batch if batch else None
    
    def stream_batches(self, modality: str = None) -> Generator[Dict, None, None]:
        """Generator contínuo de batches"""
        while self.is_running:
            batch = self.get_batch(modality)
            if batch:
                yield batch
            else:
                time.sleep(0.01)
    
    async def stream_batches_async(self, modality: str = None) -> AsyncGenerator[Dict, None]:
        """Async generator contínuo de batches"""
        while self.is_running:
            batch = self.get_batch(modality)
            if batch:
                yield batch
            else:
                await asyncio.sleep(0.01)
    
    def get_stats(self) -> Dict:
        """Retorna estatísticas do streaming"""
        stats = dict(self.stats)
        stats["buffer_sizes"] = {mod: len(buf) for mod, buf in self.buffers.items()}
        stats["active_sources"] = list(self.active_sources.keys())
        stats["is_running"] = self.is_running
        return stats
    
    def remove_source(self, source_name: str):
        """Remove uma fonte específica"""
        if source_name in self.active_sources:
            source = self.active_sources[source_name]
            
            if source["type"] == "webcam":
                # Webcam will stop when is_running becomes False
                pass
            elif source["type"] == "microphone":
                # Microphone will stop when is_running becomes False
                pass
            elif source["type"] == "file_watch":
                source["observer"].stop()
                source["observer"].join()
            
            del self.active_sources[source_name]
            logger.info(f"Removed source: {source_name}")


async def demo_realtime_streaming():
    """Demo de streaming em tempo real"""
    loader = RealTimeStreamLoader(buffer_size=100, batch_size=8)
    loader.start()
    
    print("="*60)
    print("REAL-TIME STREAMING DEMO")
    print("="*60)
    
    # Adicionar fontes (comentadas as que requerem hardware)
    # loader.add_webcam_source(0)  # Requer webcam
    # loader.add_microphone_source()  # Requer microfone
    # loader.add_screen_capture_source()  # Requer mss
    
    # Adicionar fonte de arquivo
    loader.add_file_watch_source("./data/incoming", modality="text")
    
    # Simular dados entrando
    async def simulate_data():
        for i in range(20):
            with loader.locks["text"]:
                loader.buffers["text"].append({
                    "data": f"Sample text {i}",
                    "timestamp": datetime.now().isoformat(),
                    "source": "simulator",
                    "modality": "text"
                })
                loader.stats["samples_received"] += 1
            await asyncio.sleep(0.5)
    
    # Consumir batches
    async def consume_batches():
        count = 0
        async for batch in loader.stream_batches_async():
            print(f"\nBatch {count}:")
            for mod, data in batch.items():
                print(f"  {mod}: shape={data['data'].shape if hasattr(data['data'], 'shape') else len(data['data'])}")
            count += 1
            if count >= 5:
                break
    
    # Run both tasks
    await asyncio.gather(
        simulate_data(),
        consume_batches()
    )
    
    # Stats
    print("\n" + "="*60)
    print("STREAMING STATS")
    print("="*60)
    print(json.dumps(loader.get_stats(), indent=2))
    
    loader.stop()


if __name__ == "__main__":
    asyncio.run(demo_realtime_streaming())
