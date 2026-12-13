"""Collect trajectories using a neural Q scorer or random baseline; no weight updates."""
import argparse
import json
from pathlib import Path
import random

from environment import GameEnvironment
from focus_plan import candidate_plans


def choose_action(observation, rng):
    templates = observation['feasible'][observation['decision_side']]['actions']
    # Advance regularly even if focus toggles or other free operations remain available.
    template = next(t for t in templates if t['action_id'] == 'proceed') if rng.random() < 0.3 else rng.choice(templates)
    params = {}
    for spec in template['parameters']:
        name, kind = spec['name'], spec['kind']
        if kind == 'focus_plan':
            params[name] = rng.choice(candidate_plans(observation['state'], spec, rng))
        elif kind == 'continuous':
            # Stay away from open boundaries and float32 rounding at endpoints.
            params[name] = spec['min'] + (spec['max'] - spec['min']) * rng.uniform(0.1, 0.9)
        elif kind == 'player':
            params[name] = rng.choice(spec['targets'])
        elif kind == 'enum':
            params[name] = rng.choice(spec['values'])
        elif kind == 'boolean':
            params[name] = bool(rng.randrange(2))
        else:
            raise ValueError(f'Unsupported parameter kind: {kind}')
    return {'action_id': template['action_id'], 'actor': template['actor'], 'parameters': params}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/runs/trajectories.jsonl'))
    parser.add_argument('--policy', choices=['neural', 'random'], default='neural')
    parser.add_argument('--model-seed', type=int, default=0)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--continuous-samples', type=int, default=2)
    parser.add_argument('--torch-threads', type=int, default=1)
    args = parser.parse_args()
    if args.episodes < 1 or not -(2**31) <= args.seed <= 2**31 - args.episodes:
        parser.error('episodes must be positive and every episode seed must fit int32')
    if args.continuous_samples < 1 or args.torch_threads < 1:
        parser.error('continuous-samples and torch-threads must be positive')
    if not 0 <= args.model_seed < 2**63:
        parser.error('model-seed must be in [0, 2**63)')
    if args.policy == 'random' and args.checkpoint:
        parser.error('--checkpoint requires --policy neural')
    config = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}
    policy = None
    policy_info = {'type': args.policy}
    model_path = args.output.with_suffix('.model.pt')
    if args.policy == 'neural':
        import torch
        from encoder import Encoder
        from model import create_model, load_model, save_model, checkpoint_metadata
        from policy import NeuralPolicy
        torch.set_num_threads(args.torch_threads)
        encoder = Encoder()
        model = (load_model(args.checkpoint, encoder) if args.checkpoint else create_model(args.model_seed,
            uses_match_clock=config.get('max_game_seconds') is not None,
            uses_phase_budget=config.get('max_actions_per_phase') is not None))
        policy = NeuralPolicy(model, encoder=encoder, continuous_samples=args.continuous_samples)
        policy_info.update({
            'model': checkpoint_metadata(encoder, model), 'model_seed': args.model_seed if not args.checkpoint else None,
            'checkpoint_source': str(args.checkpoint.resolve()) if args.checkpoint else None,
            'weights_file': str(model_path.resolve()), 'torch_version': str(torch.__version__),
            'continuous_samples': args.continuous_samples,
        })
        if model_path.exists():
            parser.error(f'Model output already exists: {model_path}')
        print(f"Neural policy: {sum(p.numel() for p in model.parameters()):,} parameters; "
              + ('loaded checkpoint' if args.checkpoint else 'random initialization, not trained')
              + '; weights remain fixed.')
    # Exclusive creation prevents accidentally replacing an earlier training run.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream, GameEnvironment() as env:
        if policy is not None:
            save_model(model_path, model, encoder)
        for episode in range(args.episodes):
            seed = args.seed + episode
            rng = random.Random(seed)
            obs, info = env.reset(seed=seed, config=config)
            stream.write(json.dumps({'type': 'reset', 'observation': obs, 'info': info, 'policy': policy_info}) + '\n')
            while True:
                if policy is None:
                    action, decision = choose_action(obs, rng), {'policy': 'random'}
                else:
                    action, decision = policy.choose_action(obs, rng)
                next_obs, rewards, terminated, truncated, info = env.step(action)
                stream.write(json.dumps({
                    'type': 'step', 'observation': obs, 'acting_side': obs['decision_side'],
                    'action': action, 'rewards': rewards, 'next_observation': next_obs,
                    'terminated': terminated, 'truncated': truncated, 'info': info, 'decision': decision,
                }) + '\n')
                obs = next_obs
                if terminated or truncated:
                    stream.flush()
                    print(f"episode={episode} seed={seed} steps={info['step_id']} score={obs['state']['score']} reason={info['termination_reason']}")
                    break


if __name__ == '__main__':
    main()
