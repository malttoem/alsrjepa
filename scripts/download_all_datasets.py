#!/usr/bin/env python3
"""
Dataset Downloader - Omni-Modal ALSRJEPA
Baixa todos os datasets públicos, gratuitos e amostras grátis disponíveis
Suporta: texto, imagem, áudio, vídeo, tabular, time-series, multimodal
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from datasets import load_dataset, list_datasets
    import requests
    import huggingface_hub
    HAS_HF = True
except ImportError:
    HAS_HF = False
    logger.warning("HuggingFace datasets não disponível. Instale: pip install datasets huggingface_hub")

# Lista abrangente de datasets públicos gratuitos
OMNI_MODAL_DATASETS = {
    # === TEXTO ===
    "text": [
        {"name": "ag_news", "type": "text_classification", "size": "small"},
        {"name": "imdb", "type": "sentiment", "size": "medium"},
        {"name": "glue", "subset": "mrpc", "type": "paraphrase", "size": "small"},
        {"name": "squad", "type": "qa", "size": "medium"},
        {"name": "wikitext", "subset": "wikitext-2", "type": "language_modeling", "size": "small"},
        {"name": "amazon_polarity", "type": "sentiment", "size": "large"},
        {"name": "dbpedia_14", "type": "classification", "size": "medium"},
        {"name": "yahoo_answers_topics", "type": "qa", "size": "large"},
        {"name": "common_voice", "subset": "en", "type": "speech_text", "size": "huge", "note": "sample only"},
        {"name": "multi_news", "type": "summarization", "size": "large"},
        {"name": "arxiv", "type": "scientific", "size": "huge", "note": "sample only"},
        {"name": "pubmed", "type": "medical", "size": "huge", "note": "sample only"},
        {"name": "bookcorpusopen", "type": "books", "size": "huge"},
        {"name": "oscar", "subset": "unshuffled_deduplicated_en", "type": "web", "size": "huge", "note": "sample only"},
        {"name": "c4", "subset": "en", "type": "web", "size": "huge", "note": "sample only"},
        {"name": "pile", "subset": "test", "type": "diverse", "size": "huge", "note": "sample only"},
    ],
    
    # === IMAGEM ===
    "image": [
        {"name": "cifar10", "type": "classification", "size": "small"},
        {"name": "cifar100", "type": "classification", "size": "small"},
        {"name": "mnist", "type": "digits", "size": "small"},
        {"name": "fashion_mnist", "type": "clothing", "size": "small"},
        {"name": "svhn", "type": "digits", "size": "medium"},
        {"name": "stl10", "type": "objects", "size": "small"},
        {"name": "imagenet-1k", "type": "classification", "size": "huge", "note": "sample via TFDS"},
        {"name": "coco", "subset": "2017", "type": "detection", "size": "large", "note": "sample only"},
        {"name": "voc", "subset": "2012", "type": "segmentation", "size": "medium"},
        {"name": "ade20k", "type": "segmentation", "size": "medium", "note": "sample only"},
        {"name": "celeba", "type": "faces", "size": "large", "note": "sample only"},
        {"name": "lsun", "subset": "bedroom", "type": "scenes", "size": "huge", "note": "sample only"},
        {"name": "ffhq", "type": "faces", "size": "large", "note": "sample only"},
        {"name": "open_images_v6", "type": "detection", "size": "huge", "note": "sample only"},
    ],
    
    # === AUDIO ===
    "audio": [
        {"name": "librispeech_asr", "subset": "clean", "type": "speech", "size": "large", "note": "sample only"},
        {"name": "common_voice", "subset": "en", "type": "speech", "size": "huge", "note": "sample only"},
        {"name": "speech_commands", "subset": "v0.02", "type": "commands", "size": "medium"},
        {"name": "gtzan", "type": "music_genre", "size": "small"},
        {"name": "esc50", "type": "environmental", "size": "small"},
        {"name": "urbansound8k", "type": "urban", "size": "small"},
        {"name": "audioset", "type": "general", "size": "huge", "note": "sample only"},
        {"name": "fma_small", "type": "music", "size": "medium"},
    ],
    
    # === VÍDEO ===
    "video": [
        {"name": "kinetics", "subset": "400", "type": "action", "size": "huge", "note": "sample only"},
        {"name": "ucf101", "type": "action", "size": "medium"},
        {"name": "hmdb51", "type": "action", "size": "small"},
        {"name": "activitynet", "type": "activity", "size": "large", "note": "sample only"},
        {"name": "moments_in_time", "type": "temporal", "size": "huge", "note": "sample only"},
        {"name": "aviary", "type": "birds", "size": "medium", "note": "sample only"},
    ],
    
    # === TABULAR / TIME-SERIES ===
    "tabular": [
        {"name": "rossmann-store-sales", "type": "sales", "size": "medium"},
        {"name": "store-sales-time-series-forecasting", "type": "retail", "size": "large"},
        {"name": "wikipedia-web-traffic", "type": "traffic", "size": "large"},
        {"name": "electricity-load-diagrams", "type": "utility", "size": "medium"},
        {"name": "air-quality", "type": "sensor", "size": "medium"},
        {"name": "weather", "type": "meteorological", "size": "large"},
        {"name": "stock-prices", "type": "financial", "size": "medium"},
        {"name": "crypto-daily", "type": "financial", "size": "small"},
    ],
    
    # === MULTIMODAL ===
    "multimodal": [
        {"name": "laion/laion2B-en", "type": "image-text", "size": "huge", "note": "sample only"},
        {"name": "conceptual-captions", "type": "image-text", "size": "large", "note": "sample only"},
        {"name": "coco_captions", "type": "image-text", "size": "medium"},
        {"name": "flickr30k", "type": "image-text", "size": "medium"},
        {"name": "visual_genome", "type": "image-text-graph", "size": "large", "note": "sample only"},
        {"name": "howto100m", "type": "video-text", "size": "huge", "note": "sample only"},
        {"name": "webvid", "type": "video-text", "size": "huge", "note": "sample only"},
        {"name": "msr-vtt", "type": "video-text", "size": "medium"},
        {"name": "didemo", "type": "video-text", "size": "small"},
    ],
    
    # === CIÊNCIA / ESPECIALIZADO ===
    "science": [
        {"name": "arxiv", "type": "papers", "size": "huge", "note": "sample only"},
        {"name": "pubmed", "type": "medical", "size": "huge", "note": "sample only"},
        {"name": "pmc", "type": "medical", "size": "huge", "note": "sample only"},
        {"name": "chembl", "type": "chemistry", "size": "huge", "note": "sample only"},
        {"name": "zinc", "type": "molecules", "size": "huge", "note": "sample only"},
        {"name": "protein_net", "type": "proteins", "size": "medium"},
        {"name": "tocofn", "type": "materials", "size": "small"},
        {"name": "climate_data", "type": "climate", "size": "large"},
    ],
    
    # === CÓDIGO ===
    "code": [
        {"name": "codeparrot/github-code", "type": "code", "size": "huge", "note": "sample only"},
        {"name": "bigquery-public-data.github_repos", "type": "code", "size": "huge", "note": "sample only"},
        {"name": "code_x_glue", "subset": "text_to_code", "type": "code-gen", "size": "medium"},
        {"name": "humaneval", "type": "code-eval", "size": "small"},
        {"name": "mbpp", "type": "code-eval", "size": "small"},
        {"name": "codexglue", "type": "code-understanding", "size": "medium"},
    ],
}

# Datasets de amostra grátis de serviços pagos
FREE_TIER_DATASETS = [
    {"provider": "aws", "name": "aws-public-datasets", "note": "S3 public buckets"},
    {"provider": "gcp", "name": "google-cloud-public-datasets", "note": "BigQuery public datasets"},
    {"provider": "azure", "name": "azure-open-datasets", "note": "Azure Open Datasets"},
    {"provider": "scaleai", "name": "scaleai-sample", "note": "Sample annotated data"},
    {"provider": "labelbox", "name": "labelbox-sample", "note": "Sample training data"},
    {"provider": "snowflake", "name": "snowflake-marketplace-free", "note": "Free tier datasets"},
]


class OmniModalDatasetDownloader:
    """Downloader para datasets omni-modais"""
    
    def __init__(self, output_dir: str = "./data/raw", max_samples_per_dataset: int = 10000):
        self.output_dir = Path(output_dir)
        self.max_samples = max_samples_per_dataset
        self.downloaded_datasets = []
        self.failed_datasets = []
        
        # Create output directories
        for modality in OMNI_MODAL_DATASETS.keys():
            (self.output_dir / modality).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directory: {self.output_dir.absolute()}")
    
    def download_huggingface_dataset(self, dataset_info: Dict) -> bool:
        """Baixa dataset do Hugging Face"""
        if not HAS_HF:
            logger.error("HuggingFace datasets library not available")
            return False
        
        try:
            name = dataset_info["name"]
            subset = dataset_info.get("subset", None)
            note = dataset_info.get("note", "")
            
            logger.info(f"Downloading: {name}" + (f" ({subset})" if subset else ""))
            
            # Determine split and size
            split = "train"
            if "sample" in note.lower() or "tiny" in note.lower():
                # Para datasets huge, pegar apenas sample
                ds = load_dataset(name, subset, split=f"{split}[:{self.max_samples}]")
            else:
                ds = load_dataset(name, subset, split=split)
                # Limitar se for muito grande
                if len(ds) > self.max_samples:
                    ds = ds.select(range(self.max_samples))
            
            # Save to disk
            modality = self._detect_modality(dataset_info)
            save_path = self.output_dir / modality / name.replace("/", "_")
            if subset:
                save_path = save_path / subset
            
            ds.save_to_disk(str(save_path))
            
            # Record metadata
            metadata = {
                "name": name,
                "subset": subset,
                "modality": modality,
                "samples": len(ds),
                "path": str(save_path),
                "note": note,
            }
            self.downloaded_datasets.append(metadata)
            
            logger.info(f"✓ Saved {len(ds)} samples to {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to download {dataset_info['name']}: {str(e)}")
            self.failed_datasets.append({**dataset_info, "error": str(e)})
            return False
    
    def _detect_modality(self, dataset_info: Dict) -> str:
        """Detecta modalidade baseada no tipo"""
        type_map = {
            "text_classification": "text",
            "sentiment": "text",
            "paraphrase": "text",
            "qa": "text",
            "language_modeling": "text",
            "classification": "text",
            "speech_text": "multimodal",
            "summarization": "text",
            "scientific": "text",
            "medical": "science",
            "books": "text",
            "web": "text",
            "diverse": "text",
            "digits": "image",
            "objects": "image",
            "scenes": "image",
            "faces": "image",
            "segmentation": "image",
            "detection": "image",
            "speech": "audio",
            "commands": "audio",
            "music_genre": "audio",
            "environmental": "audio",
            "urban": "audio",
            "general": "audio",
            "music": "audio",
            "action": "video",
            "activity": "video",
            "temporal": "video",
            "sales": "tabular",
            "retail": "tabular",
            "traffic": "tabular",
            "utility": "tabular",
            "sensor": "tabular",
            "meteorological": "tabular",
            "financial": "tabular",
            "image-text": "multimodal",
            "image-text-graph": "multimodal",
            "video-text": "multimodal",
            "papers": "science",
            "chemistry": "science",
            "molecules": "science",
            "proteins": "science",
            "materials": "science",
            "climate": "science",
            "code": "code",
            "code-gen": "code",
            "code-eval": "code",
            "code-understanding": "code",
        }
        
        dtype = dataset_info.get("type", "text")
        return type_map.get(dtype, "text")
    
    def download_all_text_datasets(self, limit: int = None):
        """Baixa todos datasets de texto"""
        datasets = OMNI_MODAL_DATASETS["text"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} text datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_image_datasets(self, limit: int = None):
        """Baixa todos datasets de imagem"""
        datasets = OMNI_MODAL_DATASETS["image"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} image datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_audio_datasets(self, limit: int = None):
        """Baixa todos datasets de áudio"""
        datasets = OMNI_MODAL_DATASETS["audio"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} audio datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_video_datasets(self, limit: int = None):
        """Baixa todos datasets de vídeo"""
        datasets = OMNI_MODAL_DATASETS["video"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} video datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_tabular_datasets(self, limit: int = None):
        """Baixa todos datasets tabulares/time-series"""
        datasets = OMNI_MODAL_DATASETS["tabular"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} tabular datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_multimodal_datasets(self, limit: int = None):
        """Baixa todos datasets multimodais"""
        datasets = OMNI_MODAL_DATASETS["multimodal"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} multimodal datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_science_datasets(self, limit: int = None):
        """Baixa todos datasets científicos"""
        datasets = OMNI_MODAL_DATASETS["science"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} science datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_all_code_datasets(self, limit: int = None):
        """Baixa todos datasets de código"""
        datasets = OMNI_MODAL_DATASETS["code"]
        if limit:
            datasets = datasets[:limit]
        
        logger.info(f"Downloading {len(datasets)} code datasets...")
        for ds in datasets:
            self.download_huggingface_dataset(ds)
    
    def download_everything(self, per_category_limit: int = None):
        """Baixa TUDO - todos os datasets de todas as modalidades"""
        logger.info("=" * 60)
        logger.info("STARTING OMNIMODAL DATASET DOWNLOAD")
        logger.info("=" * 60)
        
        total_datasets = sum(len(v) for v in OMNI_MODAL_DATASETS.values())
        logger.info(f"Total datasets to download: {total_datasets}")
        
        if per_category_limit:
            logger.info(f"Limited to {per_category_limit} per category")
        
        # Download all categories
        self.download_all_text_datasets(limit=per_category_limit)
        self.download_all_image_datasets(limit=per_category_limit)
        self.download_all_audio_datasets(limit=per_category_limit)
        self.download_all_video_datasets(limit=per_category_limit)
        self.download_all_tabular_datasets(limit=per_category_limit)
        self.download_all_multimodal_datasets(limit=per_category_limit)
        self.download_all_science_datasets(limit=per_category_limit)
        self.download_all_code_datasets(limit=per_category_limit)
        
        # Save manifest
        self.save_manifest()
    
    def save_manifest(self):
        """Salva manifesto de todos datasets baixados"""
        manifest = {
            "downloaded": self.downloaded_datasets,
            "failed": self.failed_datasets,
            "summary": {
                "total_attempted": len(self.downloaded_datasets) + len(self.failed_datasets),
                "successful": len(self.downloaded_datasets),
                "failed": len(self.failed_datasets),
                "by_modality": {}
            }
        }
        
        # Count by modality
        for ds in self.downloaded_datasets:
            mod = ds["modality"]
            if mod not in manifest["summary"]["by_modality"]:
                manifest["summary"]["by_modality"][mod] = 0
            manifest["summary"]["by_modality"][mod] += 1
        
        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"\n{'='*60}")
        logger.info("DOWNLOAD SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Successful: {manifest['summary']['successful']}")
        logger.info(f"Failed: {manifest['summary']['failed']}")
        logger.info(f"By modality: {manifest['summary']['by_modality']}")
        logger.info(f"Manifest saved to: {manifest_path}")
        
        if self.failed_datasets:
            logger.warning("\nFailed datasets:")
            for fd in self.failed_datasets:
                logger.warning(f"  - {fd['name']}: {fd.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(description="Download all public datasets for omni-modal training")
    parser.add_argument("--output_dir", type=str, default="./data/raw", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=10000, help="Max samples per dataset")
    parser.add_argument("--category", type=str, choices=list(OMNI_MODAL_DATASETS.keys()) + ["all"], 
                       default="all", help="Category to download")
    parser.add_argument("--limit", type=int, default=None, help="Limit datasets per category")
    
    args = parser.parse_args()
    
    downloader = OmniModalDatasetDownloader(
        output_dir=args.output_dir,
        max_samples_per_dataset=args.max_samples
    )
    
    if args.category == "all":
        downloader.download_everything(per_category_limit=args.limit)
    elif args.category == "text":
        downloader.download_all_text_datasets(limit=args.limit)
    elif args.category == "image":
        downloader.download_all_image_datasets(limit=args.limit)
    elif args.category == "audio":
        downloader.download_all_audio_datasets(limit=args.limit)
    elif args.category == "video":
        downloader.download_all_video_datasets(limit=args.limit)
    elif args.category == "tabular":
        downloader.download_all_tabular_datasets(limit=args.limit)
    elif args.category == "multimodal":
        downloader.download_all_multimodal_datasets(limit=args.limit)
    elif args.category == "science":
        downloader.download_all_science_datasets(limit=args.limit)
    elif args.category == "code":
        downloader.download_all_code_datasets(limit=args.limit)


if __name__ == "__main__":
    main()
