# Machine Learning Training Script Template

```python
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.example_model import ExampleModel
from datasets.example_dataset import ExampleDataset


class Trainer:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = ExampleModel().to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=1e-4,
        )

    def train(self):

        dataset = ExampleDataset()

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
        )

        self.model.train()

        for epoch in range(10):

            for batch in loader:

                # Forward pass

                # Compute loss

                # Backpropagation

                # Optimizer step

                pass

        self.save_model()

    def save_model(self):

        output = Path("models/checkpoints")

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            self.model.state_dict(),
            output / "model.pt",
        )


if __name__ == "__main__":

    Trainer().train()
```

---

# Responsibilities

Training scripts should

- Load datasets
- Train models
- Save checkpoints
- Log metrics
- Support resuming training

---

# Should NOT

- Expose REST APIs
- Perform frontend logic
- Handle WebSockets
- Contain deployment logic

---

# Checklist

- [ ] Dataset documented
- [ ] Checkpoints saved
- [ ] Metrics logged
- [ ] Reproducible
- [ ] Configurable