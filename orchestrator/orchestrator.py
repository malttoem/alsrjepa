import torch
from agents.agent import MultiAgentSystem
from orchestrator.a2a_protocol import A2AProtocol
from agents.autogen_integration import AutoGenIntegration
from latent_space.encoder import OmniModalEncoder
from memory.spacetimedb_backend import SpaceTimeDBBackend

class Orchestrator:
    def __init__(
        self,
        autogen_enabled: bool = False,
        agents_config: list[dict] | None = None,
        provider: str | None = None,
        provider_credentials: dict | None = None,
        spacetimedb_url: str | None = None,
        latent_dim: int = 512,
        use_pretrained_encoders: bool = False,
    ):
        self.encoder = OmniModalEncoder(latent_dim=latent_dim, use_pretrained=use_pretrained_encoders)
        self.agent_system = MultiAgentSystem()
        self.a2a = A2AProtocol()
        self.autogen = AutoGenIntegration(
            enabled=autogen_enabled,
            agents_config=agents_config,
            provider=provider,
            provider_credentials=provider_credentials,
        )
        self.history = SpaceTimeDBBackend(remote_url=spacetimedb_url)

    def process_query(self, query_data, modality):
        latent = self.encoder(modality, query_data)
        result = self.agent_system.process(latent)
        return result

    def send_agent_message(self, source: str, target: str, topic: str, payload: dict):
        return self.a2a.send_message(source, target, topic, payload)

    def register_agent(self, agent_name: str, agent_config: dict = None):
        self.autogen.register_agent(agent_name, agent_config)

    def dispatch_task(self, task: dict, execute: bool = False) -> dict:
        route = self.autogen.route(task)
        self.log_task(task, route)
        if execute:
            execution = self.autogen.execute(task)
            self.log_task(task, execution)
            route['execution'] = execution
        return route

    def dispatch_and_execute_task(self, task: dict) -> dict:
        return self.dispatch_task(task, execute=True)

    def log_task(self, task: dict, metadata: dict):
        self.history.store(task, {'metadata': metadata}, {'logged': True})

    def recursive_loop(self, initial_input, max_iterations=10):
        current = initial_input
        for iteration in range(max_iterations):
            decision = torch.randn_like(current)
            action_result = self.agent_system.process(decision)
            self.send_agent_message(
                source='orchestrator',
                target='agent_system',
                topic='recursive_step',
                payload={'iteration': iteration}
            )
            if torch.norm(action_result - current) < 0.1:
                break
            current = action_result
        return current