"""
Preprocessing Pipeline for ALSRJEPA
Converte datasets brutos em formato unificado para treinamento.
Gera manifestos JSON e extrai features básicas.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import argparse

# Tenta importar bibliotecas opcionais
try:
    from datasets import load_from_disk
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

try:
    from PIL import Image
    import numpy as np
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

class DataPreprocessor:
    def __init__(self, raw_dir: str = "./data/raw", processed_dir: str = "./data/processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Estrutura de saída
        self.manifest = {
            "text": [],
            "audio": [],
            "image": [],
            "multimodal": []
        }

    def process_text(self):
        """Processa datasets de texto."""
        print("\n📝 Processando textos...")
        text_dir = self.raw_dir / "text"
        output_text = self.processed_dir / "text"
        output_text.mkdir(exist_ok=True)
        
        if not text_dir.exists():
            print("Nenhum dado de texto encontrado.")
            return

        all_texts = []
        for dataset_path in text_dir.iterdir():
            if not dataset_path.is_dir():
                continue
                
            print(f"  Lendo {dataset_path.name}...")
            try:
                if HAS_DATASETS:
                    ds = load_from_disk(str(dataset_path))
                    # Extrai texto de diferentes formatos
                    texts = []
                    for item in ds:
                        if isinstance(item, dict):
                            # Tenta encontrar chaves comuns de texto
                            for key in ['text', 'content', 'sentence', 'paragraph']:
                                if key in item and isinstance(item[key], str):
                                    texts.append(item[key])
                                    break
                        elif isinstance(item, str):
                            texts.append(item)
                    
                    all_texts.extend(texts)
                    print(f"    Extraídos {len(texts)} samples.")
                else:
                    print("    ⚠️ datasets library não disponível, pulando.")
            except Exception as e:
                print(f"    Erro: {e}")

        # Salva textos consolidados
        if all_texts:
            # Cria arquivo único com amostras
            sample_size = min(10000, len(all_texts))
            sampled_texts = random.sample(all_texts, sample_size)
            
            with open(output_text / "corpus.txt", "w", encoding="utf-8") as f:
                for text in sampled_texts:
                    f.write(text + "\n")
            
            # Adiciona ao manifesto
            self.manifest["text"] = [{
                "path": str(output_text / "corpus.txt"),
                "count": len(sampled_texts),
                "type": "text"
            }]
            print(f"✅ {len(sampled_texts)} textos salvos em corpus.txt")

    def process_audio(self):
        """Processa datasets de áudio (apenas cria manifesto)."""
        print("\n🎵 Processando áudio...")
        audio_dir = self.raw_dir / "audio"
        
        if not audio_dir.exists():
            print("Nenhum dado de áudio encontrado.")
            return
            
        # Para áudio, apenas listamos os arquivos disponíveis
        # O carregamento real será feito on-the-fly durante o treino
        audio_files = []
        for dataset_path in audio_dir.iterdir():
            if dataset_path.is_dir():
                for split_dir in dataset_path.iterdir():
                    if split_dir.is_dir():
                        # Conta arquivos .wav, .flac, etc
                        count = len(list(split_dir.glob("*.wav"))) + len(list(split_dir.glob("*.flac")))
                        if count > 0:
                            audio_files.append({
                                "path": str(split_dir),
                                "count": count,
                                "type": "audio"
                            })
        
        self.manifest["audio"] = audio_files
        print(f"✅ {len(audio_files)} diretórios de áudio mapeados")

    def process_images(self):
        """Processa datasets de imagem."""
        print("\n🖼️ Processando imagens...")
        image_dir = self.raw_dir / "image"
        output_image = self.processed_dir / "image"
        output_image.mkdir(exist_ok=True)
        
        if not image_dir.exists():
            print("Nenhum dado de imagem encontrado.")
            return
        
        image_list = []
        for dataset_path in image_dir.iterdir():
            if not dataset_path.is_dir():
                continue
            
            print(f"  Escaneando {dataset_path.name}...")
            # Procura por subdiretórios ou arquivos diretos
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
                files = list(dataset_path.rglob(ext))
                for img_path in files[:500]:  # Limite por dataset
                    image_list.append(str(img_path))
        
        # Salva lista de caminhos
        if image_list:
            with open(output_image / "image_paths.json", "w") as f:
                json.dump(image_list, f)
            
            self.manifest["image"] = [{
                "path": str(output_image / "image_paths.json"),
                "count": len(image_list),
                "type": "image"
            }]
            print(f"✅ {len(image_list)} caminhos de imagem salvos")

    def process_multimodal(self):
        """Processa dados multimodais (imagem+texto)."""
        print("\n🔗 Processando multimodal...")
        mm_dir = self.raw_dir / "multimodal"
        output_mm = self.processed_dir / "multimodal"
        output_mm.mkdir(exist_ok=True)
        
        if not mm_dir.exists():
            print("Nenhum dado multimodal encontrado.")
            return
        
        # Exemplo: Flickr30k tem imagens e legendas
        pairs = []
        for dataset_path in mm_dir.iterdir():
            if not dataset_path.is_dir():
                continue
            
            try:
                if HAS_DATASETS:
                    ds = load_from_disk(str(dataset_path))
                    for item in ds:
                        # Estrutura típica: image + caption/text
                        pair = {}
                        if 'image' in item or 'img' in item:
                            pair['image_ref'] = "available"  # Placeholder
                        if 'caption' in item or 'text' in item:
                            cap = item.get('caption') or item.get('text')
                            if isinstance(cap, str):
                                pair['text'] = cap
                            elif isinstance(cap, list) and len(cap) > 0:
                                pair['text'] = cap[0]
                        
                        if pair:
                            pairs.append(pair)
            except Exception as e:
                print(f"  Erro: {e}")
        
        if pairs:
            with open(output_mm / "pairs.json", "w") as f:
                json.dump(pairs[:1000], f)  # Amostra
            
            self.manifest["multimodal"] = [{
                "path": str(output_mm / "pairs.json"),
                "count": len(pairs),
                "type": "multimodal"
            }]
            print(f"✅ {len(pairs)} pares multimodais encontrados")

    def save_manifest(self):
        """Salva o manifesto completo."""
        manifest_path = self.processed_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(self.manifest, f, indent=2)
        print(f"\n📋 Manifesto salvo em: {manifest_path}")
        
        # Resumo
        print("\n📊 Resumo dos dados:")
        for modality, items in self.manifest.items():
            total = sum(item.get('count', 0) for item in items)
            print(f"  {modality.upper()}: {total} items")

    def run(self):
        """Executa todo o pipeline."""
        if not HAS_DATASETS:
            print("⚠️ Aviso: 'datasets' não instalado. Algumas funcionalidades limitadas.")
        
        self.process_text()
        self.process_audio()
        self.process_images()
        self.process_multimodal()
        self.save_manifest()

def main():
    parser = argparse.ArgumentParser(description="Preprocessamento para ALSRJEPA")
    parser.add_argument("--raw_dir", default="./data/raw", help="Diretório dos dados brutos")
    parser.add_argument("--processed_dir", default="./data/processed", help="Diretório de saída")
    
    args = parser.parse_args()
    
    preprocessor = DataPreprocessor(raw_dir=args.raw_dir, processed_dir=args.processed_dir)
    preprocessor.run()

if __name__ == "__main__":
    main()
