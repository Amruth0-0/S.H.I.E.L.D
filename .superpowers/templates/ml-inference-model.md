# Machine Learning Inference Template

```python
from pathlib import Path

import torch

from models.example_model import ExampleModel


class InferenceModel:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = ExampleModel()

        self.model.load_state_dict(
            torch.load(
                Path("models/checkpoints/model.pt"),
                map_location=self.device,
            )
        )

        self.model.to(self.device)

        self.model.eval()

    @torch.no_grad()
    def predict(self, inputs):

        prediction = self.model(inputs)

        return prediction
```

---

# Responsibilities

Inference modules should

- Load models once
- Accept validated inputs
- Return structured predictions
- Hide framework details

---

# Should NOT

- Train models
- Modify datasets
- Handle HTTP requests
- Access UI components

---

# Checklist

- [ ] Model loaded once
- [ ] No gradients
- [ ] Structured output
- [ ] Error handling
- [ ] Documented interface