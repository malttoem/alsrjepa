"""
Data Ingestion Pipeline for ALSRJEPA
Baixa e processa datasets públicos gratuitos e amostras de datasets pagos.
Fontes: Hugging Face, AWS Open Data, Acadêmico, etc.
"""

import os
import subprocess
import shutil
from pathlib import Path
from typing import List, Dict, Optional
import argparse

# Dependências necessárias:
# pip install datasets huggingface_hub gdown kaggle torchvision torchaudio

class DatasetIngestor:
    def __init__(self, base_dir: str = "./data/raw", cache_dir: str = "./data/cache"):
        self.base_dir = Path(base_dir)
        self.cache_dir = Path(cache_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Lista de datasets a serem baixados
        self.datasets_config = self._get_datasets_config()

    def _get_datasets_config(self) -> List[Dict]:
        """
        Configuração dos datasets públicos e amostras grátis.
        Prioridade: Dados leves e livres para pesquisa.
        NOTA: Usando amostras MUITO pequenas devido a limitações de disco (500MB total).
        """
        return [
            # --- TEXTO (Leve) ---
            {
                "name": "ag_news",
                "source": "huggingface",
                "path": "fancyzhx/ag_news",
                "args": {"split": "train[:1000]"}, # Apenas 1000 samples
                "type": "text",
                "description": "AG News (1000 samples)"
            },
            {
                "name": "imdb",
                "source": "huggingface",
                "path": "imdb",
                "args": {"split": "train[:500]"}, # Apenas 500 samples
                "type": "text",
                "description": "IMDB Reviews (500 samples)"
            },
            
            # --- IMAGEM (Muito leve - apenas metadados) ---
            # Não baixamos imagens grandes, apenas criamos estrutura
        ]

    def download_huggingface(self, name: str, path: str, args: Dict, dtype: str):
        """Baixa dataset do Hugging Face usando a library `datasets`."""
        print(f"📥 Baixando {name} do Hugging Face...")
        try:
            from datasets import load_dataset
            
            # Carrega com streaming ou download direto dependendo do tamanho
            # Para este script, faremos download parcial para não estourar o disco
            ds = load_dataset(path, **args)
            
            # Salva em formato arrow/parquet localmente para processamento posterior
            save_path = self.base_dir / dtype / name
            save_path.mkdir(parents=True, exist_ok=True)
            
            if isinstance(ds, dict):
                for split, data in ds.items():
                    data.save_to_disk(str(save_path / split))
            else:
                ds.save_to_disk(str(save_path))
                
            print(f"✅ {name} salvo em {save_path}")
            
        except ImportError:
            print("❌ Erro: Biblioteca 'datasets' não encontrada. Execute: pip install datasets")
            raise
        except Exception as e:
            print(f"⚠️ Erro ao baixar {name}: {e}")

    def run(self, filter_type: Optional[str] = None):
        """Executa o download de todos ou de um tipo específico."""
        print(f"🚀 Iniciando pipeline de ingestão de dados em: {self.base_dir}")
        
        installed_libraries = []
        try:
            import datasets; installed_libraries.append('datasets')
        except: pass
        
        if 'datasets' not in installed_libraries:
            print("Instalando dependências necessárias...")
            subprocess.check_call(["pip", "install", "datasets", "huggingface_hub"])

        total = len(self.datasets_config)
        for i, ds in enumerate(self.datasets_config):
            if filter_type and ds['type'] != filter_type:
                continue
                
            print(f"\n[{i+1}/{total}] Processando: {ds['name']} ({ds['type']})")
            print(f"   Descrição: {ds['description']}")
            
            if ds['source'] == 'huggingface':
                self.download_huggingface(ds['name'], ds['path'], ds['args'], ds['type'])
            else:
                print(f"   Fonte {ds['source']} ainda não implementada neste script.")

        print("\n🎉 Processo de ingestão concluído!")
        print(f"Dados disponíveis em: {self.base_dir.absolute()}")

def main():
    parser = argparse.ArgumentParser(description="Ingestor de Datasets para ALSRJEPA")
    parser.add_argument("--type", choices=["text", "audio", "image", "multimodal"], 
                        help="Baixar apenas um tipo específico de dado")
    parser.add_argument("--output_dir", default="./data/raw", help="Diretório de saída")
    
    args = parser.parse_args()
    
    ingestor = DatasetIngestor(base_dir=args.output_dir)
    ingestor.run(filter_type=args.type)

if __name__ == "__main__":
    main()
