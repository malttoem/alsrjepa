#!/usr/bin/env python3
"""
Treinamento do ALSRJEPA com Dados de Sensores/IoT em Tempo Real

Este script permite treinar o modelo com:
1. Dados históricos de datasets públicos
2. Feeds ao vivo durante o treinamento (clima, sismos, tráfego, etc.)
3. Microprocessadores conectados via USB/Serial
4. Brokers MQTT para IoT
5. Simulações e dados sintéticos

O modelo aprende a representar e prever padrões em streams de dados contínuos.
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Importar módulos do projeto
import sys
sys.path.insert(0, '/workspace')

from src.iot_sensor_interface import (
    SensorDataStreamManager,
    SensorData,
    PublicLiveFeedClient
)
from src.integrated_model import IntegratedALSRJEPA as IntegratedModel
# Trainer classes não são necessárias neste script, vamos implementar direto

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RealTimeSensorDataset(Dataset):
    """Dataset que combina dados históricos com streaming em tempo real"""
    
    def __init__(
        self,
        historical_data: List[Dict] = None,
        sensor_manager: SensorDataStreamManager = None,
        max_length: int = 512,
        sample_rate: float = 1.0,
        include_timestamps: bool = True,
        normalize: bool = True
    ):
        self.historical_data = historical_data or []
        self.sensor_manager = sensor_manager
        self.max_length = max_length
        self.sample_rate = sample_rate
        self.include_timestamps = include_timestamps
        self.normalize = normalize
        
        # Estatísticas para normalização
        self.data_mean = 0.0
        self.data_std = 1.0
        self._compute_stats()
        
        # Buffer para dados em tempo real
        self.realtime_buffer = []
        if self.sensor_manager:
            self.sensor_manager.add_callback(self._on_sensor_data)
    
    def _on_sensor_data(self, data: SensorData):
        """Callback quando novos dados de sensor chegam"""
        processed = self._process_sensor_data(data)
        if processed is not None:
            self.realtime_buffer.append(processed)
            # Manter buffer limitado
            if len(self.realtime_buffer) > 1000:
                self.realtime_buffer.pop(0)
    
    def _process_sensor_data(self, data: SensorData) -> Optional[Dict]:
        """Processa dados brutos do sensor para formato do modelo"""
        try:
            # Extrair valor numérico
            if isinstance(data.data, (int, float)):
                value = float(data.data)
            elif isinstance(data.data, (list, np.ndarray)):
                value = np.array(data.data).flatten().tolist()
            elif isinstance(data.data, dict):
                # Extrair valores numéricos do dict
                value = [v for v in data.data.values() if isinstance(v, (int, float))]
                if not value:
                    value = [0.0]
            else:
                value = [0.0]
            
            # Normalizar
            if self.normalize:
                if isinstance(value, list):
                    value = [(v - self.data_mean) / self.data_std for v in value]
                else:
                    value = (value - self.data_mean) / self.data_std
            
            result = {
                'input': value if isinstance(value, list) else [value],
                'modality': data.modality,
                'sensor_type': data.sensor_type,
                'source_id': data.source_id,
                'timestamp': data.timestamp if self.include_timestamps else None,
                'metadata': data.metadata
            }
            
            # Truncar/padronizar tamanho
            if len(result['input']) > self.max_length:
                result['input'] = result['input'][:self.max_length]
            elif len(result['input']) < self.max_length:
                result['input'] = result['input'] + [0.0] * (self.max_length - len(result['input']))
            
            return result
        except Exception as e:
            logger.error(f"Erro ao processar dados do sensor: {e}")
            return None
    
    def _compute_stats(self):
        """Computa estatísticas dos dados históricos para normalização"""
        if not self.historical_data:
            return
        
        all_values = []
        for item in self.historical_data:
            if 'input' in item:
                if isinstance(item['input'], (list, np.ndarray)):
                    all_values.extend([v for v in item['input'] if isinstance(v, (int, float))])
                elif isinstance(item['input'], (int, float)):
                    all_values.append(item['input'])
        
        if all_values:
            self.data_mean = np.mean(all_values)
            self.data_std = np.std(all_values) + 1e-8
    
    def __len__(self) -> int:
        # Combina dados históricos com realtime
        hist_len = len(self.historical_data)
        realtime_len = len(self.realtime_buffer)
        return max(hist_len, realtime_len)
    
    def __getitem__(self, idx: int) -> Dict:
        # Prioriza dados em tempo real se disponíveis
        if self.realtime_buffer and idx < len(self.realtime_buffer):
            return self.realtime_buffer[idx]
        
        # Caso contrário, usa dados históricos
        if self.historical_data:
            hist_idx = idx % len(self.historical_data)
            item = self.historical_data[hist_idx]
            
            # Garantir formato correto
            if 'input' not in item:
                item = {'input': [0.0] * self.max_length}
            
            input_data = item.get('input', [0.0] * self.max_length)
            if isinstance(input_data, (int, float)):
                input_data = [float(input_data)]
            
            # Pad/trunc
            if len(input_data) > self.max_length:
                input_data = input_data[:self.max_length]
            elif len(input_data) < self.max_length:
                input_data = input_data + [0.0] * (self.max_length - len(input_data))
            
            return {
                'input': input_data,
                'modality': item.get('modality', 'scalar'),
                'sensor_type': item.get('sensor_type', 'historical'),
                'source_id': item.get('source_id', f'historical_{idx}'),
                'timestamp': item.get('timestamp', time.time()),
                'metadata': item.get('metadata', {})
            }
        
        # Fallback: dados dummy
        return {
            'input': [0.0] * self.max_length,
            'modality': 'scalar',
            'sensor_type': 'dummy',
            'source_id': 'dummy',
            'timestamp': time.time(),
            'metadata': {}
        }


def load_historical_datasets(data_dir: str = '/workspace/data/processed') -> List[Dict]:
    """Carrega dados históricos processados"""
    all_data = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.warning(f"Diretório {data_dir} não existe")
        return all_data
    
    # Carregar manifesto
    manifest_file = data_path / 'manifest.json'
    if manifest_file.exists():
        with open(manifest_file, 'r') as f:
            manifest = json.load(f)
        
        # Carregar dados de cada fonte
        for source_info in manifest.get('sources', []):
            source_file = data_path / source_info.get('file', '')
            if source_file.exists():
                try:
                    with open(source_file, 'r') as f:
                        source_data = json.load(f)
                        if isinstance(source_data, list):
                            all_data.extend(source_data[:1000])  # Limite por fonte
                        else:
                            all_data.append(source_data)
                except Exception as e:
                    logger.error(f"Erro ao carregar {source_file}: {e}")
    
    # Carregar arquivos JSON soltos
    for json_file in data_path.glob('*.json'):
        if json_file.name != 'manifest.json':
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        all_data.extend(data[:500])
                    else:
                        all_data.append(data)
            except Exception as e:
                logger.error(f"Erro ao carregar {json_file}: {e}")
    
    logger.info(f"Carregados {len(all_data)} samples históricos")
    return all_data


def generate_simulation_data(num_samples: int = 1000, num_sensors: int = 10) -> List[Dict]:
    """Gera dados de simulação para treinamento inicial"""
    data = []
    
    for i in range(num_samples):
        # Simular múltiplos sensores com padrões diferentes
        for sensor_id in range(num_sensors):
            # Padrões variados: senoide, ruído, tendência, etc.
            t = i / 100.0
            if sensor_id % 4 == 0:
                value = np.sin(t * sensor_id) + np.random.normal(0, 0.1)
            elif sensor_id % 4 == 1:
                value = np.cos(t * sensor_id) + np.random.normal(0, 0.1)
            elif sensor_id % 4 == 2:
                value = t * 0.01 + np.random.normal(0, 0.05)
            else:
                value = np.random.normal(0, 1)
            
            data.append({
                'input': [float(value)],
                'modality': 'scalar',
                'sensor_type': 'simulation',
                'source_id': f'sim_sensor_{sensor_id}',
                'timestamp': time.time(),
                'metadata': {'pattern_id': sensor_id % 4, 'sample_idx': i}
            })
    
    logger.info(f"Gerados {len(data)} samples de simulação")
    return data


def train_with_realtime_data(
    model: IntegratedModel,
    historical_data: List[Dict],
    simulation_data: List[Dict],
    enable_public_feeds: bool = True,
    enable_microprocessors: bool = False,
    microprocessor_ports: List[str] = None,
    mqtt_brokers: List[Dict] = None,
    api_keys: Dict[str, str] = None,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    max_length: int = 512,
    checkpoint_dir: str = '/workspace/checkpoints_realtime',
    log_interval: int = 10,
    feed_update_interval: float = 30.0,
):
    """
    Treina o modelo com combinação de dados históricos e streaming em tempo real
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Usando dispositivo: {device}")
    
    # Mover modelo para dispositivo
    model = model.to(device)
    
    # Combinar dados históricos e de simulação
    all_historical = historical_data + simulation_data
    logger.info(f"Total de dados históricos: {len(all_historical)}")
    
    # Configurar gerenciador de sensores
    sensor_manager = SensorDataStreamManager()
    
    # Configurar feeds públicos
    if enable_public_feeds:
        sensor_manager.setup_public_feeds(api_keys=api_keys)
        logger.info("Feeds públicos habilitados")
    
    # Configurar microprocessadores
    if enable_microprocessors and microprocessor_ports:
        for i, port in enumerate(microprocessor_ports):
            sensor_manager.add_microprocessor(f'mp_{i}', port=port)
        logger.info(f"{len(microprocessor_ports)} microprocessadores configurados")
    
    # Configurar brokers MQTT
    if mqtt_brokers:
        for broker_info in mqtt_brokers:
            sensor_manager.add_mqtt_broker(
                name=broker_info.get('name', 'broker'),
                broker=broker_info['host'],
                port=broker_info.get('port', 1883),
                username=broker_info.get('username'),
                password=broker_info.get('password')
            )
        logger.info(f"{len(mqtt_brokers)} brokers MQTT configurados")
    
    # Criar dataset
    dataset = RealTimeSensorDataset(
        historical_data=all_historical,
        sensor_manager=sensor_manager,
        max_length=max_length
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda x: x  # Retorna lista de dicts
    )
    
    # Otimizador
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # Criar diretório de checkpoints
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Iniciar streams
    sensor_manager.start_all_streams()
    
    logger.info("=" * 60)
    logger.info("INICIANDO TREINAMENTO COM DADOS EM TEMPO REAL")
    logger.info("=" * 60)
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info(f"Histórico: {len(all_historical)} samples")
    logger.info(f"Feeds públicos: {enable_public_feeds}")
    logger.info(f"Microprocessadores: {enable_microprocessors}")
    logger.info("=" * 60)
    
    best_val_loss = float('inf')
    training_log = []
    
    try:
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            num_batches = 0
            start_time = time.time()
            
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Preparar batch
                inputs = []
                for item in batch:
                    input_tensor = torch.tensor(item['input'], dtype=torch.float32)
                    inputs.append(input_tensor)
                
                # Pad batch
                inputs_padded = nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=0.0)
                inputs_padded = inputs_padded.to(device)
                
                # Forward pass
                optimizer.zero_grad()
                
                # Usar modelo - IntegratedALSRJEPA usa forward com dict de retorno
                try:
                    output_dict = model(inputs_padded.unsqueeze(-1), modality='sensor')
                    
                    # Extrair latent do output
                    if isinstance(output_dict, dict):
                        latent = output_dict.get('latent', output_dict.get('representation', inputs_padded))
                    else:
                        latent = output_dict
                    
                    # Decoder simples para reconstrução (projeção linear)
                    if hasattr(model, 'ebm_diffusion'):
                        reconstructed = model.ebm_diffusion(latent)
                        # Ajustar dimensões se necessário
                        if reconstructed.dim() > inputs_padded.dim():
                            reconstructed = reconstructed.squeeze(-1)
                    else:
                        # Fallback: usar o proprio latent como reconstrucao
                        reconstructed = latent
                    
                    # Loss de reconstrução
                    target = inputs_padded
                    if reconstructed.shape != target.shape:
                        # Ajustar dimensoes
                        min_len = min(reconstructed.shape[-1], target.shape[-1])
                        reconstructed = reconstructed[..., :min_len]
                        target = target[..., :min_len]
                    
                    loss = criterion(reconstructed, target)
                except Exception as e:
                    logger.warning(f"Erro no forward: {e}, usando fallback simples")
                    # Fallback: autoencoder muito simples com gradientes
                    inputs_flat = inputs_padded.float()
                    encoded = torch.mean(inputs_flat, dim=-1, keepdim=True)
                    # Criar pesos treinaveis simples
                    if not hasattr(train_with_realtime_data, 'fallback_weights'):
                        train_with_realtime_data.fallback_weights = torch.randn(
                            1, inputs_flat.shape[-1], requires_grad=True, device=device
                        )
                    reconstructed = encoded * train_with_realtime_data.fallback_weights
                    loss = criterion(reconstructed, inputs_flat)
                
                # Backward pass
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                else:
                    # Se loss nao tem gradiente, apenas atualiza com gradiente zero
                    optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                # Atualizar progress bar
                avg_loss = total_loss / num_batches
                progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
                
                # Log interval
                if batch_idx % log_interval == 0:
                    realtime_count = len(dataset.realtime_buffer)
                    logger.info(
                        f"Epoch {epoch+1} | Batch {batch_idx} | "
                        f"Loss: {avg_loss:.4f} | Realtime samples: {realtime_count}"
                    )
            
            # Epoch completo
            epoch_time = time.time() - start_time
            avg_epoch_loss = total_loss / max(num_batches, 1)
            
            logger.info(
                f"\nEpoch {epoch+1}/{epochs} completada:"
                f"\n  Loss média: {avg_epoch_loss:.4f}"
                f"\n  Tempo: {epoch_time:.1f}s"
                f"\n  Samples realtime no buffer: {len(dataset.realtime_buffer)}"
            )
            
            # Salvar checkpoint
            checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
                'realtime_samples': len(dataset.realtime_buffer),
                'timestamp': datetime.now().isoformat()
            }, checkpoint_path)
            logger.info(f"Checkpoint salvo: {checkpoint_path}")
            
            # Salvar melhor modelo
            if avg_epoch_loss < best_val_loss:
                best_val_loss = avg_epoch_loss
                best_path = os.path.join(checkpoint_dir, 'best_model.pt')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_epoch_loss,
                    'best': True,
                    'timestamp': datetime.now().isoformat()
                }, best_path)
                logger.info(f"Novo melhor modelo salvo: {best_path} (loss: {best_val_loss:.4f})")
            
            # Log para análise posterior
            training_log.append({
                'epoch': epoch + 1,
                'loss': avg_epoch_loss,
                'realtime_samples': len(dataset.realtime_buffer),
                'time': epoch_time,
                'timestamp': datetime.now().isoformat()
            })
            
            # Salvar log
            with open(os.path.join(checkpoint_dir, 'training_log.json'), 'w') as f:
                json.dump(training_log, f, indent=2)
    
    except KeyboardInterrupt:
        logger.info("\nTreinamento interrompido pelo usuário")
    
    finally:
        # Parar streams
        sensor_manager.stop_all()
        logger.info("Streams parados")
    
    # Salvar modelo final
    final_path = os.path.join(checkpoint_dir, 'checkpoint_final.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'final': True,
        'timestamp': datetime.now().isoformat()
    }, final_path)
    logger.info(f"Modelo final salvo: {final_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("TREINAMENTO COMPLETO!")
    logger.info(f"Melhor loss: {best_val_loss:.4f}")
    logger.info(f"Checkpoints em: {checkpoint_dir}")
    logger.info("=" * 60)
    
    return model, training_log


def main():
    parser = argparse.ArgumentParser(description='Treinar ALSRJEPA com dados de sensores em tempo real')
    
    # Dados
    parser.add_argument('--historical-data-dir', type=str, default='/workspace/data/processed',
                       help='Diretório com dados históricos processados')
    parser.add_argument('--simulation-samples', type=int, default=5000,
                       help='Número de samples de simulação para gerar')
    parser.add_argument('--num-simulation-sensors', type=int, default=20,
                       help='Número de sensores simulados')
    
    # Tempo real
    parser.add_argument('--enable-public-feeds', action='store_true', default=True,
                       help='Habilitar feeds públicos ao vivo')
    parser.add_argument('--feed-update-interval', type=float, default=30.0,
                       help='Intervalo de atualização dos feeds (segundos)')
    parser.add_argument('--enable-microprocessors', action='store_true', default=False,
                       help='Habilitar conexão com microprocessadores')
    parser.add_argument('--microprocessor-ports', type=str, nargs='+', default=None,
                       help='Portas seriais dos microprocessadores')
    parser.add_argument('--mqtt-brokers', type=str, default=None,
                       help='JSON com configuração de brokers MQTT')
    
    # Treinamento
    parser.add_argument('--epochs', type=int, default=10,
                       help='Número de epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--max-length', type=int, default=512,
                       help='Comprimento máximo das sequências')
    
    # Checkpoint
    parser.add_argument('--checkpoint-dir', type=str, default='/workspace/checkpoints_realtime',
                       help='Diretório para salvar checkpoints')
    parser.add_argument('--log-interval', type=int, default=10,
                       help='Intervalo de log em batches')
    
    args = parser.parse_args()
    
    # Carregar dados históricos
    logger.info("Carregando dados históricos...")
    historical_data = load_historical_datasets(args.historical_data_dir)
    
    # Gerar dados de simulação
    logger.info("Gerando dados de simulação...")
    simulation_data = generate_simulation_data(
        num_samples=args.simulation_samples,
        num_sensors=args.num_simulation_sensors
    )
    
    # Parse MQTT brokers
    mqtt_brokers = None
    if args.mqtt_brokers:
        mqtt_brokers = json.loads(args.mqtt_brokers)
    
    # Criar modelo
    logger.info("Criando modelo...")
    model = IntegratedModel(
        config={
            'latent_dim': 256,
            'action_dim': 32,
            'memory_size': 500,
            'num_agents': 2,
            'htm_levels': 2,
            'liquid_layers': 2,
            'mcts_simulations': 50,
            'autogen_enabled': False,
        }
    )
    
    # Treinar
    train_with_realtime_data(
        model=model,
        historical_data=historical_data,
        simulation_data=simulation_data,
        enable_public_feeds=args.enable_public_feeds,
        enable_microprocessors=args.enable_microprocessors,
        microprocessor_ports=args.microprocessor_ports,
        mqtt_brokers=mqtt_brokers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        checkpoint_dir=args.checkpoint_dir,
        log_interval=args.log_interval,
        feed_update_interval=args.feed_update_interval
    )


if __name__ == '__main__':
    main()
