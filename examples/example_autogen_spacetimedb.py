import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from orchestrator.orchestrator import Orchestrator
from memory.spacetimedb_backend import SpaceTimeDBBackend


def main():
    print("ALSRJEPA - AutoGen / A2A + SpaceTimeDB Example")
    
    orchestrator = Orchestrator()
    orchestrator.register_agent('reasoner', {'role': 'reasoning'})
    orchestrator.register_agent('vision', {'role': 'vision'})
    orchestrator.register_agent('memory', {'role': 'memory'})

    task = {
        'type': 'analysis',
        'content': 'interpret latent state and build context',
        'priority': 'high'
    }

    route = orchestrator.dispatch_task(task)
    print('Route result:')
    print(route)

    print('\nSending A2A message...')
    message = orchestrator.send_agent_message(
        source='controller',
        target='reasoner',
        topic='task_update',
        payload={'task': task}
    )
    print(message)

    print('\nStoring context in SpaceTimeDB-inspired backend...')
    backend = SpaceTimeDBBackend(db_path=':memory:')
    backend.store([0.1, 0.2, 0.3], {'modality': 'text', 'task': task}, {'status': 'cached'})
    recent = backend.retrieve_recent(limit=1)
    print('Recent history:', recent)

    print('\nQuery by context:')
    results = backend.query_by_context('text')
    print(results)

    print('\nExample complete.')


if __name__ == '__main__':
    main()
