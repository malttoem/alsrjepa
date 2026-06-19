#!/usr/bin/env python3
"""
Omni-Modal Data Processor - ALSRJEPA
Processa todos os tipos de dados: texto, imagem, áudio, vídeo, tabular, time-series
Prepara dados para treinamento omni-modal com suporte a streaming em tempo real
"""

import os
import sys
import json
import glob
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Generator
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import numpy as np
    from PIL import Image
    import librosa
    import cv2
    import pandas as pd
    from datasets import load_from_disk
    HAS_MULTIMODAL = True
except ImportError as e:
    HAS_MULTIMODAL = False
    logger.warning(f"Multimodal libraries not fully available: {e}")


class OmniModalProcessor:
    """Processador omni-modal para todos os tipos de dados"""
    
    def __init__(self, 
                 output_dir: str = "./data/processed",
                 text_max_length: int = 512,
                 image_size: tuple = (224, 224),
                 audio_sample_rate: int = 16000,
                 audio_duration: int = 5,
                 video_frames: int = 16,
                 normalization: str = "zscore"):
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurações por modalidade
        self.config = {
            "text": {"max_length": text_max_length},
            "image": {"size": image_size},
            "audio": {"sample_rate": audio_sample_rate, "duration": audio_duration},
            "video": {"frames": video_frames, "frame_size": (112, 112)},
            "tabular": {"normalization": normalization},
        }
        
        self.processed_manifest = []
        self.stats = {
            "text": 0, "image": 0, "audio": 0, 
            "video": 0, "tabular": 0, "multimodal": 0
        }
    
    def process_all_datasets(self, raw_data_dir: str = "./data/raw") -> Dict:
        """Processa todos os datasets baixados"""
        raw_dir = Path(raw_data_dir)
        
        if not raw_dir.exists():
            logger.error(f"Raw data directory not found: {raw_dir}")
            return {}
        
        logger.info("=" * 60)
        logger.info("PROCESSING ALL OMNIMODAL DATASETS")
        logger.info("=" * 60)
        
        # Process each modality
        for modality in ["text", "image", "audio", "video", "tabular", "multimodal"]:
            modality_dir = raw_dir / modality
            if modality_dir.exists():
                logger.info(f"\nProcessing {modality} datasets...")
                self._process_modality(modality, modality_dir)
        
        # Save manifest
        self._save_manifest()
        
        return {
            "stats": self.stats,
            "manifest": self.processed_manifest,
            "output_dir": str(self.output_dir)
        }
    
    def _process_modality(self, modality: str, data_dir: Path):
        """Processa datasets de uma modalidade específica"""
        for dataset_path in data_dir.iterdir():
            if dataset_path.is_dir():
                try:
                    logger.info(f"  Processing: {dataset_path.name}")
                    
                    if modality == "text":
                        self._process_text_dataset(dataset_path)
                    elif modality == "image":
                        self._process_image_dataset(dataset_path)
                    elif modality == "audio":
                        self._process_audio_dataset(dataset_path)
                    elif modality == "video":
                        self._process_video_dataset(dataset_path)
                    elif modality == "tabular":
                        self._process_tabular_dataset(dataset_path)
                    elif modality == "multimodal":
                        self._process_multimodal_dataset(dataset_path)
                        
                except Exception as e:
                    logger.error(f"    ✗ Error processing {dataset_path.name}: {e}")
    
    def _process_text_dataset(self, dataset_path: Path):
        """Processa dataset de texto"""
        try:
            # Load HF dataset
            ds = load_from_disk(str(dataset_path))
            
            # Extract text fields
            texts = []
            for item in ds:
                text_fields = [v for k, v in item.items() if isinstance(v, str)]
                if text_fields:
                    combined_text = " ".join(text_fields)
                    texts.append({
                        "text": combined_text[:self.config["text"]["max_length"]],
                        "metadata": {k: v for k, v in item.items() if not isinstance(v, str)}
                    })
            
            # Save processed
            output_path = self.output_dir / "text" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(texts, f)
            
            self.stats["text"] += len(texts)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "text",
                "samples": len(texts),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(texts)} text samples")
            
        except Exception as e:
            logger.error(f"    ✗ Text processing failed: {e}")
    
    def _process_image_dataset(self, dataset_path: Path):
        """Processa dataset de imagens"""
        try:
            ds = load_from_disk(str(dataset_path))
            
            images_processed = []
            for idx, item in enumerate(ds):
                # Find image field
                img = None
                for k, v in item.items():
                    if hasattr(v, 'convert') or (isinstance(v, dict) and 'path' in v):
                        if hasattr(v, 'convert'):
                            img = v
                        break
                
                if img is None and 'image' in item:
                    img = item['image']
                
                if img:
                    # Resize and normalize
                    img = img.resize(self.config["image"]["size"], Image.Resampling.LANCZOS)
                    img_array = np.array(img).astype(np.float32) / 255.0
                    
                    images_processed.append({
                        "image": img_array.tolist(),
                        "shape": img_array.shape,
                        "metadata": {k: v for k, v in item.items() 
                                   if k not in ['image'] and not hasattr(v, 'convert')}
                    })
                    
                    if len(images_processed) >= 1000:  # Limit per dataset
                        break
            
            # Save
            output_path = self.output_dir / "image" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(images_processed, f)
            
            self.stats["image"] += len(images_processed)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "image",
                "samples": len(images_processed),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(images_processed)} images")
            
        except Exception as e:
            logger.error(f"    ✗ Image processing failed: {e}")
    
    def _process_audio_dataset(self, dataset_path: Path):
        """Processa dataset de áudio"""
        try:
            ds = load_from_disk(str(dataset_path))
            
            audios_processed = []
            for idx, item in enumerate(ds):
                # Find audio field
                audio = None
                for k, v in item.items():
                    if isinstance(v, dict) and 'array' in v:
                        audio = v['array']
                        sr = v.get('sampling_rate', self.config["audio"]["sample_rate"])
                        break
                
                if audio is not None:
                    # Resample if needed
                    if sr != self.config["audio"]["sample_rate"]:
                        import librosa
                        audio = librosa.resample(
                            audio, 
                            orig_sr=sr, 
                            target_sr=self.config["audio"]["sample_rate"]
                        )
                    
                    # Take fixed duration
                    max_samples = self.config["audio"]["sample_rate"] * self.config["audio"]["duration"]
                    audio = audio[:max_samples]
                    
                    # Extract features (MFCC)
                    mfcc = librosa.feature.mfcc(
                        y=audio, 
                        sr=self.config["audio"]["sample_rate"],
                        n_mfcc=40
                    )
                    
                    audios_processed.append({
                        "mfcc": mfcc.tolist(),
                        "raw": audio.tolist(),
                        "shape": mfcc.shape,
                        "metadata": {k: v for k, v in item.items() 
                                   if k not in ['audio']}
                    })
                    
                    if len(audios_processed) >= 500:
                        break
            
            # Save
            output_path = self.output_dir / "audio" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(audios_processed, f)
            
            self.stats["audio"] += len(audios_processed)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "audio",
                "samples": len(audios_processed),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(audios_processed)} audio samples")
            
        except Exception as e:
            logger.error(f"    ✗ Audio processing failed: {e}")
    
    def _process_video_dataset(self, dataset_path: Path):
        """Processa dataset de vídeos"""
        try:
            ds = load_from_disk(str(dataset_path))
            
            videos_processed = []
            for idx, item in enumerate(ds):
                # Find video frames
                frames = []
                for k, v in item.items():
                    if isinstance(v, list) and len(v) > 0:
                        if hasattr(v[0], 'convert'):  # PIL Images
                            frames = v
                            break
                
                if frames:
                    # Sample fixed number of frames
                    step = max(1, len(frames) // self.config["video"]["frames"])
                    sampled_frames = frames[::step][:self.config["video"]["frames"]]
                    
                    # Process frames
                    processed_frames = []
                    for frame in sampled_frames:
                        img = frame.resize(self.config["video"]["frame_size"], Image.Resampling.LANCZOS)
                        img_array = np.array(img).astype(np.float32) / 255.0
                        processed_frames.append(img_array.tolist())
                    
                    videos_processed.append({
                        "frames": processed_frames,
                        "num_frames": len(processed_frames),
                        "shape": processed_frames[0].shape if processed_frames else None,
                        "metadata": {k: v for k, v in item.items() 
                                   if k not in ['video', 'frames']}
                    })
                    
                    if len(videos_processed) >= 200:
                        break
            
            # Save
            output_path = self.output_dir / "video" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(videos_processed, f)
            
            self.stats["video"] += len(videos_processed)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "video",
                "samples": len(videos_processed),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(videos_processed)} video samples")
            
        except Exception as e:
            logger.error(f"    ✗ Video processing failed: {e}")
    
    def _process_tabular_dataset(self, dataset_path: Path):
        """Processa dataset tabular/time-series"""
        try:
            ds = load_from_disk(str(dataset_path))
            
            tabular_processed = []
            numeric_cols = []
            
            # Convert to DataFrame-like structure
            for idx, item in enumerate(ds):
                row = {}
                for k, v in item.items():
                    if isinstance(v, (int, float)):
                        row[k] = v
                        if k not in numeric_cols:
                            numeric_cols.append(k)
                    elif isinstance(v, str):
                        row[k] = v
                
                if row:
                    tabular_processed.append(row)
                    
                    if len(tabular_processed) >= 5000:
                        break
            
            # Normalize numeric columns
            if numeric_cols and tabular_processed:
                df = pd.DataFrame(tabular_processed)
                for col in numeric_cols:
                    if col in df.columns:
                        mean = df[col].mean()
                        std = df[col].std()
                        if std > 0:
                            df[col] = (df[col] - mean) / std
                
                tabular_processed = df.to_dict('records')
            
            # Save
            output_path = self.output_dir / "tabular" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(tabular_processed, f)
            
            self.stats["tabular"] += len(tabular_processed)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "tabular",
                "samples": len(tabular_processed),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(tabular_processed)} tabular samples")
            
        except Exception as e:
            logger.error(f"    ✗ Tabular processing failed: {e}")
    
    def _process_multimodal_dataset(self, dataset_path: Path):
        """Processa dataset multimodal (ex: image-text, video-text)"""
        try:
            ds = load_from_disk(str(dataset_path))
            
            multimodal_processed = []
            for idx, item in enumerate(ds):
                sample = {"modalities": [], "metadata": {}}
                
                # Detect and process each modality
                for k, v in item.items():
                    if isinstance(v, str) and len(v) > 10:
                        # Text
                        sample["modalities"].append({
                            "type": "text",
                            "field": k,
                            "data": v[:512]
                        })
                    elif hasattr(v, 'convert'):
                        # Image
                        img = v.resize((224, 224), Image.Resampling.LANCZOS)
                        img_array = np.array(img).astype(np.float32) / 255.0
                        sample["modalities"].append({
                            "type": "image",
                            "field": k,
                            "data": img_array.tolist()
                        })
                    elif isinstance(v, dict) and 'array' in v:
                        # Audio
                        audio = v['array']
                        sample["modalities"].append({
                            "type": "audio",
                            "field": k,
                            "data": audio[:16000].tolist()  # 1 second
                        })
                
                if len(sample["modalities"]) > 1:
                    multimodal_processed.append(sample)
                    
                    if len(multimodal_processed) >= 500:
                        break
            
            # Save
            output_path = self.output_dir / "multimodal" / dataset_path.name
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "processed.json", "w") as f:
                json.dump(multimodal_processed, f)
            
            self.stats["multimodal"] += len(multimodal_processed)
            self.processed_manifest.append({
                "source": str(dataset_path),
                "modality": "multimodal",
                "samples": len(multimodal_processed),
                "output": str(output_path)
            })
            
            logger.info(f"    ✓ Processed {len(multimodal_processed)} multimodal samples")
            
        except Exception as e:
            logger.error(f"    ✗ Multimodal processing failed: {e}")
    
    def _save_manifest(self):
        """Salva manifesto final"""
        manifest = {
            "timestamp": datetime.now().isoformat(),
            "stats": self.stats,
            "total_samples": sum(self.stats.values()),
            "datasets": self.processed_manifest,
            "config": self.config
        }
        
        manifest_path = self.output_dir / "omnimodal_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"\n{'='*60}")
        logger.info("PROCESSING COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"Total samples processed: {manifest['total_samples']}")
        logger.info(f"By modality:")
        for mod, count in self.stats.items():
            logger.info(f"  {mod}: {count}")
        logger.info(f"Manifest saved to: {manifest_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Process all omni-modal datasets")
    parser.add_argument("--raw_dir", type=str, default="./data/raw", help="Raw data directory")
    parser.add_argument("--output_dir", type=str, default="./data/processed", help="Output directory")
    parser.add_argument("--text_max_length", type=int, default=512)
    parser.add_argument("--image_size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--audio_sample_rate", type=int, default=16000)
    parser.add_argument("--audio_duration", type=int, default=5)
    parser.add_argument("--video_frames", type=int, default=16)
    
    args = parser.parse_args()
    
    processor = OmniModalProcessor(
        output_dir=args.output_dir,
        text_max_length=args.text_max_length,
        image_size=tuple(args.image_size),
        audio_sample_rate=args.audio_sample_rate,
        audio_duration=args.audio_duration,
        video_frames=args.video_frames
    )
    
    result = processor.process_all_datasets(raw_data_dir=args.raw_dir)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(json.dumps(result["stats"], indent=2))


if __name__ == "__main__":
    main()
