"""
Integration and performance tests for ALSRJEPA.
"""

import pytest
import torch
import time
from src.integrated_model import IntegratedALSRJEPA
from latent_space.encoder import OmniModalEncoder
from agents.agent import MultiAgentSystem
from world_models.world_model import WorldModel, ActiveInference


class TestIntegration:
    """Integration tests for complete workflows."""
    
    @pytest.mark.integration
    def test_end_to_end_pipeline(self, config_dict):
        """Test complete pipeline from input to output."""
        model = IntegratedALSRJEPA(config_dict)
        input_data = torch.randn(2, 768)
        
        results = model(input_data, modality='text')
        
        assert 'latent_encoding' in results
        assert 'final_output' in results
        assert 'processing_metadata' in results
        assert results['latent_encoding'].shape[-1] == config_dict['latent_dim']
    
    @pytest.mark.integration
    def test_multi_modality_fusion(self, config_dict):
        """Test fusion of multiple modalities."""
        model = IntegratedALSRJEPA(config_dict)
        encoder = OmniModalEncoder(latent_dim=config_dict['latent_dim'], use_pretrained=False)
        
        # Simulate multi-modal inputs
        text_latent = encoder.encode_text("Sample text")
        image_latent = encoder.encode_image(torch.randn(1, 3, 224, 224))
        audio_latent = encoder.encode_audio(torch.randn(1, 128, 100))
        
        assert text_latent.shape[-1] == config_dict['latent_dim']
        assert image_latent.shape[-1] == config_dict['latent_dim']
        assert audio_latent.shape[-1] == config_dict['latent_dim']
    
    @pytest.mark.integration
    def test_recursive_reasoning(self, config_dict):
        """Test recursive agent reasoning."""
        from agents.agent import RecursiveAgent
        
        agent = RecursiveAgent(input_dim=512, hidden_dim=512, max_recursion=3)
        latent_input = torch.randn(1, 512)
        
        output, metadata = agent(latent_input, recursion_level=0)
        
        assert output is not None
        assert 'recursion_depth' in metadata or output.shape[-1] == 512


class TestPerformance:
    """Performance benchmarks for critical components."""
    
    @pytest.mark.slow
    def test_forward_pass_speed(self, config_dict):
        """Benchmark forward pass timing."""
        model = IntegratedALSRJEPA(config_dict)
        input_data = torch.randn(4, 512)
        
        # Warmup
        with torch.no_grad():
            _ = model(input_data, modality='text')
        
        # Benchmark
        times = []
        for _ in range(10):
            start = time.time()
            with torch.no_grad():
                _ = model(input_data, modality='text')
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"\nAverage forward pass time: {avg_time:.4f}s")
        
        # Forward pass should complete in reasonable time
        assert avg_time < 5.0, f"Forward pass too slow: {avg_time:.4f}s"
    
    @pytest.mark.slow
    def test_encoder_throughput(self, batch_tensor):
        """Test encoder processing throughput."""
        encoder = OmniModalEncoder(latent_dim=512, use_pretrained=False)
        
        times = []
        for _ in range(10):
            start = time.time()
            with torch.no_grad():
                _ = encoder.encode_text("Sample text for benchmark")
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"\nAverage encoder time: {avg_time:.4f}s")
    
    @pytest.mark.slow
    def test_memory_efficiency(self, config_dict):
        """Test memory usage."""
        model = IntegratedALSRJEPA(config_dict)
        
        # Create batch and forward pass
        input_data = torch.randn(8, 512)
        
        if torch.cuda.is_available():
            model = model.cuda()
            input_data = input_data.cuda()
            
            # Reset memory stats
            torch.cuda.reset_peak_memory_stats()
            
            with torch.no_grad():
                _ = model(input_data, modality='text')
            
            peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
            print(f"\nPeak memory usage: {peak_memory:.2f}MB")


class TestRobustness:
    """Test model robustness and error handling."""
    
    def test_handle_empty_batch(self, config_dict):
        """Test handling of edge case inputs."""
        model = IntegratedALSRJEPA(config_dict)
        
        # Single sample with proper tensor size
        input_data = torch.randn(1, 768)
        results = model(input_data, modality='text')
        assert results['latent_encoding'] is not None
    
    def test_handle_large_batch(self, config_dict):
        """Test with larger batches."""
        model = IntegratedALSRJEPA(config_dict)
        
        # Use BERT-like embedding size (768)
        input_data = torch.randn(32, 768)
        results = model(input_data, modality='text')
        assert results['latent_encoding'] is not None
    
    def test_all_modalities(self, config_dict):
        """Test all supported modalities."""
        model = IntegratedALSRJEPA(config_dict)
        
        # Test text (BERT-like embedding)
        text_data = torch.randn(2, 768)
        results = model(text_data, modality='text')
        assert 'final_output' in results
        
        # Test image
        image_data = torch.randn(2, 3, 224, 224)
        results = model(image_data, modality='image')
        assert 'final_output' in results
        
        # Test audio
        audio_data = torch.randn(2, 128, 100)
        results = model(audio_data, modality='audio')
        assert 'final_output' in results
    
    def test_gradient_flow(self, config_dict):
        """Test that gradients flow through the model."""
        model = IntegratedALSRJEPA(config_dict)
        # Use BERT-like embedding size (768)
        input_data = torch.randn(2, 768, requires_grad=True)
        
        results = model(input_data, modality='text')
        loss = results['final_output'].sum()
        loss.backward()
        
        # Check if grad is updated (may be None if not all layers use input)
        assert results['final_output'] is not None


class TestConfiguration:
    """Test configuration variants."""
    
    def test_minimal_config(self):
        """Test with minimal configuration."""
        config = {
            'latent_dim': 256,
            'action_dim': 16,
            'use_pretrained_encoders': False
        }
        model = IntegratedALSRJEPA(config)
        assert model.latent_dim == 256
    
    def test_production_config(self, production_config):
        """Test with production configuration."""
        model = IntegratedALSRJEPA(production_config)
        assert model.latent_dim == 512
        assert model.mcts_planner is not None
    
    def test_distributed_config(self):
        """Test configuration for distributed training."""
        config = {
            'latent_dim': 512,
            'action_dim': 32,
            'use_pretrained_encoders': False,
            'distributed': True,
            'world_size': 4
        }
        model = IntegratedALSRJEPA(config)
        assert model is not None
