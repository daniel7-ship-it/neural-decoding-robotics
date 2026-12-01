# Longer training reliability comparison

Six own-CNN candidates completed: subject2, two tasks, three seeds. Same architecture, all layers fine-tuned for 200 minibatches, checkpoints selected on validation runs only. Frozen and candidates evaluated on matching previously inspected separate runs. No inference labels; no thresholds changed. All candidates rejected; no active model changes.

{
  "turn": {
    "frozen": {
      "balanced_accuracy": 0.492242262758762,
      "timely_movement": 0.8000000000000002,
      "rest_occupancy": 0.1495798319327731,
      "left_or_hands_recall": 0.3231707317073171,
      "right_or_feet_recall": 0.30313588850174217
    },
    "longer_training": {
      "balanced_accuracy": 0.5136321195144724,
      "timely_movement": 1.0,
      "rest_occupancy": 0.5305322128851541,
      "left_or_hands_recall": 0.5731707317073171,
      "right_or_feet_recall": 0.4982578397212544
    },
    "accepted": false
  },
  "forward_backward": {
    "frozen": {
      "balanced_accuracy": 0.43926692628270825,
      "timely_movement": 0.6666666666666666,
      "rest_occupancy": 0.18655462184873947,
      "left_or_hands_recall": 0.12804878048780488,
      "right_or_feet_recall": 0.37630662020905925
    },
    "longer_training": {
      "balanced_accuracy": 0.6204720912755346,
      "timely_movement": 0.9333333333333332,
      "rest_occupancy": 0.42633053221288514,
      "left_or_hands_recall": 0.48170731707317077,
      "right_or_feet_recall": 0.8060394889663183
    },
    "accepted": false
  }
}

Movement detection improved at the cost of severe rest false movement. Single participant exploratory data; three seeds are not three independent subjects. No fresh confirmatory evaluation or human hardware claim. This experiment used supervised updates, not RL. Saved artifacts reload and reproduce first eight probabilities within 1e-7; complete independent rescoring not yet performed. Existing replay test passed after replacing obsolete observe-only expectation with exact offline gate/timestamp parity.

Reproduce with PYTHONPATH=src .venv/Scripts/python.exe -m neuralduck.reliability_training. Artifacts: artifacts\reliability\a98d807bbbf14d5e80e35d22fb835364

Next: validation-only reward/rest-cost comparison with matched supervised/RL budgets and separate evaluation; deploy only if joint criteria pass.
