import json

import pytest

from scripts.prepare_colab import convert_rows
from scripts.train_colab import REWARDS, make_reward, training_rows
from src.common.types import Sample


def hotpot_row(i):
    return {"id": str(i), "question": "Where is Paris?", "answer": "France",
            "context": {"title": ["Paris", "Ocean"],
                        "sentences": [["Paris is in France."], ["The ocean is blue."]]},
            "supporting_facts": {"title": ["Paris"], "sent_id": [0]}}


def test_controlled_evidence_removal_preserves_gold_and_both_classes():
    rows = convert_rows([hotpot_row(i) for i in range(4)])
    assert [r["is_answerable"] for r in rows] == [True, False, True, False]
    for row in rows:
        assert row["gold_evidence"] == ["Paris is in France."]
        assert ("Paris is in France." in row["retrieved_passages"]) == row["is_answerable"]
        assert ("Paris is in France." in row["prompt"]) == row["is_answerable"]


@pytest.mark.parametrize("reward", REWARDS)
def test_trl_rewards_align_repeated_rollouts_to_their_samples(reward):
    rows = convert_rows([hotpot_row(i) for i in range(2)])
    samples = [Sample(**{k: v for k, v in r.items() if k != "prompt"}) for r in rows]
    completions = ["<evidence>Paris is in France.</evidence><answer>France</answer>",
                   "<llm>I cannot answer from the provided evidence.</llm><answer>unknown</answer>"]
    # TRL expands each prompt into its rollout group before calling rewards.
    texts = [text for text in completions for _ in range(2)]
    raw = [json.dumps({k: v for k, v in row.items() if k != "prompt"})
           for row in rows for _ in range(2)]
    expected = [REWARDS[reward](text, sample)[0]
                for text, sample in zip(completions, samples) for _ in range(2)]
    assert make_reward(reward)(texts, raw) == expected
    with pytest.raises(ValueError, match="alignment"):
        make_reward(reward)(texts, raw[:1])


def test_training_drops_overlong_prompts_without_changing_labels(tmp_path):
    rows = convert_rows([hotpot_row(i) for i in range(4)])
    rows[0]["prompt"] = "x" * 2000
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return list(text)

    kept = training_rows(path, Tokenizer(), 1536)
    assert len(kept) == 3
    assert {json.loads(r["sample_json"])["sample_id"] for r in kept} == {"1", "2", "3"}
    rows[2]["prompt"] = "x" * 2000
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="answerability class"):
        training_rows(path, Tokenizer(), 1536)
