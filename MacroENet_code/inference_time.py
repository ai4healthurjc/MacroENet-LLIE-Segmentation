"""Measures the inference time of MacroE-Net (DCE-Net) per image."""
import argparse
import statistics
import time

import torch

import util.model as model_utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, help='Path to a trained MacroE-Net model (optional)')
    parser.add_argument('--size', type=int, nargs=2, default=[256, 256], help='Image height and width')
    parser.add_argument('--repetitions', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--cpu', action='store_true', help='Force CPU even if a GPU is available')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    net = model_utils.enhance_net_nopool().to(device).eval()
    if args.model is not None:
        state_dict = torch.load(args.model, map_location=device)
        net.load_state_dict({k.replace('module.', ''): v for k, v in state_dict.items()})

    n_params = sum(p.numel() for p in net.parameters())
    n_trainable = sum(p.numel() for n, p in net.named_parameters() if n.startswith('e_conv7'))
    print(f'Parameters: {n_params} (trainable in MacroE-Net: {n_trainable})')

    x = torch.rand(1, 3, args.size[0], args.size[1], device=device)
    times = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            net(x)
        for _ in range(args.repetitions):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            net(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    name = torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'
    print(f'{args.size[0]}x{args.size[1]} on {name}: {statistics.mean(times):.2f} +- {statistics.stdev(times):.2f} ms per image')


if __name__ == '__main__':
    main()
