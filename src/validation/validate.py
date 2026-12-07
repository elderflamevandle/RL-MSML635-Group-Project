"""CLI equivalent of the notebook. Run --help for model and subset choices."""
import argparse
from validation_support.runner import load_catalog, verify_assets, ensure_base, run_validation

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', nargs='+', choices=list(load_catalog()['models']), default=['GRPO_R1'])
    parser.add_argument('--baseline', action='store_true', help='Also evaluate the unchanged base on identical inputs')
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    parser.add_argument('--max-samples', type=int, default=None, help='Optional balanced smoke-test subset; default is full validation')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args()
    ensure_base(download=False)
    print('Asset verification:',verify_assets())
    run_validation(args.model, include_baseline=args.baseline, device=args.device,
                   max_samples=args.max_samples, max_new_tokens=args.max_new_tokens, log_every=args.log_every)
