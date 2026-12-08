"""Short real-inference check for the base and every adapter."""
import argparse
from demo_support import LocalComparison, model_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    model = LocalComparison(device=args.device, max_new_tokens=16)
    question = 'Where is the observatory?'
    passages = ['The observatory is in Pinehaven.']
    result = model.compare(question, passages)
    assert list(result['results']) == list(model_labels())
    assert all(0 < row['completion_tokens'] <= 16 for row in result['results'].values())
    repeated = model.compare(question, passages, models=['Baseline'])
    assert repeated['results']['Baseline']['raw_response'] == result['results']['Baseline']['raw_response']
    assert not any(p.requires_grad for p in model.model.parameters())
    print('PASS: baseline and six adapters generated; baseline unchanged after switching; parameters frozen.')


if __name__ == '__main__':
    main()
