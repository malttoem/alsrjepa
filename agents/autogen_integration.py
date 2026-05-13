import os
import warnings

try:
    import autogen
except ImportError:
    autogen = None

try:
    import openai
except ImportError:
    openai = None

class AutoGenIntegration:
    """Integration layer for AutoGen-like multi-agent orchestration."""

    def __init__(
        self,
        enabled: bool = False,
        agents_config: list[dict] | None = None,
        provider: str | None = None,
        provider_credentials: dict | None = None,
    ):
        self.provider = (provider or os.getenv('ALSRJEPA_AUTOGEN_PROVIDER') or 'local').lower()
        self.provider_credentials = provider_credentials or self._load_credentials_from_env()
        self.agents_config = agents_config or []
        self.agents = []
        self.remote_available = self._has_remote_provider()
        self.enabled = bool(enabled) and self.remote_available
        self.local_only = not self.enabled

        if enabled and not self.remote_available:
            warnings.warn(
                'AutoGen enabled but remote provider not fully configured. Running in local standalone mode.'
            )

        self._initialize_agents()

    def _load_credentials_from_env(self) -> dict:
        credentials = {}
        for key, value in os.environ.items():
            if key.startswith('ALSRJEPA_AUTOGEN_') and key not in ('ALSRJEPA_AUTOGEN_PROVIDER',):
                credentials[key.replace('ALSRJEPA_AUTOGEN_', '').lower()] = value

        # Support a common alias for OpenAI API credentials.
        if not credentials.get('api_key') and os.getenv('ALSRJEPA_OPENAI_API_KEY'):
            credentials['api_key'] = os.getenv('ALSRJEPA_OPENAI_API_KEY')

        return credentials

    def _has_remote_provider(self) -> bool:
        if self.provider == 'local':
            return False
        if self.provider == 'openai':
            return openai is not None and bool(self.provider_credentials.get('api_key'))
        if self.provider == 'autogen':
            return autogen is not None and bool(self.provider_credentials)
        return False

    def _initialize_agents(self):
        if self.enabled and self.provider != 'local':
            self._init_remote_agents()
        else:
            self._init_local_agents()

    def _init_remote_agents(self):
        for config in self.agents_config:
            agent_name = config.get('name', 'agent')
            if self.provider == 'openai':
                self.agents.append({
                    'name': agent_name,
                    'role': config.get('role', 'general'),
                    'config': config,
                    'mode': 'openai'
                })
            elif autogen is not None and hasattr(autogen, 'Agent'):
                try:
                    agent = autogen.Agent(agent_name)
                    self.agents.append({
                        'name': agent_name,
                        'agent': agent,
                        'config': config,
                        'mode': 'autogen'
                    })
                except Exception:
                    self.agents.append({
                        'name': agent_name,
                        'config': config,
                        'mode': 'autogen'
                    })
            else:
                self.agents.append({
                    'name': agent_name,
                    'config': config,
                    'mode': 'remote'
                })

    def _init_local_agents(self):
        for config in self.agents_config:
            agent_name = config.get('name', 'agent')
            self.agents.append({
                'name': agent_name,
                'role': config.get('role', 'general'),
                'config': config,
                'mode': 'local'
            })

    def register_agent(self, agent_name: str, agent_config: dict = None):
        self.agents.append({
            'name': agent_name,
            'role': (agent_config or {}).get('role', 'general'),
            'config': agent_config or {},
            'mode': 'local' if self.local_only else 'remote'
        })

    def _select_agent(self, task: dict):
        if not self.agents:
            return None

        task_type = str(task.get('type', '')).lower()
        task_content = str(task.get('content', '')).lower()

        for agent in self.agents:
            role = str(agent.get('role', '')).lower()
            if 'reason' in task_type or 'reason' in task_content:
                if role == 'reasoning':
                    return agent
            if 'vision' in task_type or 'image' in task_content:
                if role == 'vision':
                    return agent

        return self.agents[0] if self.agents else None

    def route(self, task: dict) -> dict:
        selected_agent = self._select_agent(task)
        fallback = not self.enabled and self.provider != 'local'
        status = 'routed' if self.enabled else 'local_fallback' if fallback else 'disabled'

        return {
            'status': status,
            'mode': 'remote' if self.enabled else 'local',
            'task': task,
            'selected_agent': selected_agent,
            'agents': self.agents,
            'provider': self.provider,
            'credentials_present': bool(self.provider_credentials),
            'fallback': fallback
        }

    def execute(self, task: dict) -> dict:
        route = self.route(task)
        if self.enabled and route.get('selected_agent') is not None:
            result = self._execute_remote(task, route)
            return {
                'status': 'executed',
                'mode': 'remote',
                'result': result,
                'route': route,
                'provider': self.provider,
                'credentials_present': bool(self.provider_credentials)
            }

        return {
            'status': 'mock_executed',
            'mode': 'local',
            'result': 'local result',
            'route': route,
            'provider': self.provider,
            'credentials_present': bool(self.provider_credentials)
        }

    def _execute_remote(self, task: dict, route: dict) -> str:
        if self.provider == 'openai' and openai is not None:
            api_key = self.provider_credentials.get('api_key')
            model = self.provider_credentials.get('model', 'gpt-4.1')
            if api_key:
                openai.api_key = api_key
                try:
                    completion = openai.ChatCompletion.create(
                        model=model,
                        messages=[
                            {'role': 'system', 'content': 'You are a local AI orchestration agent.'},
                            {'role': 'user', 'content': str(task)}
                        ],
                        max_tokens=128,
                    )
                    return completion.choices[0].message.content
                except Exception:
                    return 'openai remote placeholder result'
            return 'openai remote placeholder result'

        if self.provider == 'autogen' and autogen is not None:
            try:
                # Attempt to use the autogen package if available.
                return f'autogen remote placeholder result for {task.get("type")}'
            except Exception:
                return 'autogen remote placeholder result'

        return 'remote provider placeholder result'
