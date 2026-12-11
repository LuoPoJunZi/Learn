"""Compare AdamW with Muon on a tiny, deterministic CPU regression problem."""

from __future__ import annotations

from copy import deepcopy


def train(model, optimizers, inputs, targets, steps):
    """Run the same forward and backward passes for either optimizer setup."""
    for _ in range(steps):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss = (model(inputs) - targets).square().mean()
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()


def main() -> None:
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit(
            "Install the CPU version of PyTorch; see MUON_OPTIMIZER_GUIDE.md."
        ) from exc

    if not hasattr(torch.optim, "Muon"):
        raise SystemExit("This example needs torch.optim.Muon; see MUON_OPTIMIZER_GUIDE.md.")

    torch.set_num_threads(1)
    rng = torch.Generator(device="cpu").manual_seed(17)
    train_inputs = torch.rand(192, 2, generator=rng) * 2 - 1
    eval_inputs = torch.rand(128, 2, generator=rng) * 2 - 1

    def target(inputs):
        left, right = inputs.unbind(dim=1)
        return (torch.sin(2 * left) + 0.5 * left * right).unsqueeze(1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        adam_model = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.Tanh(),
            torch.nn.Linear(16, 1),
        )
    muon_model = deepcopy(adam_model)
    train_targets, eval_targets = target(train_inputs), target(eval_inputs)

    # Apply Muon to the hidden-layer matrix only, with no overlapping parameters.
    hidden_weight = muon_model[0].weight
    remaining = [
        parameter for parameter in muon_model.parameters() if parameter is not hidden_weight
    ]
    adam = torch.optim.AdamW(adam_model.parameters(), lr=0.01, weight_decay=0.0)
    muon = torch.optim.Muon([hidden_weight], lr=0.02, weight_decay=0.0)
    companion = torch.optim.AdamW(remaining, lr=0.01, weight_decay=0.0)

    @torch.no_grad()
    def evaluate(model):
        return (model(eval_inputs) - eval_targets).square().mean().item()

    initial_mse = evaluate(adam_model)
    if evaluate(muon_model) != initial_mse:
        raise RuntimeError("Both runs must start from identical parameters.")

    steps = 100
    print(f"PyTorch: {torch.__version__}; device: CPU; updates per run: {steps}")
    print(f"Muon parameter shape: {tuple(hidden_weight.shape)}")
    print(f"AdamW companion parameter shapes: {[tuple(p.shape) for p in remaining]}")
    print(f"Initial evaluation MSE: {initial_mse:.6f}")
    for name, model, optimizers in (
        ("AdamW", adam_model, (adam,)),
        ("Muon + AdamW", muon_model, (muon, companion)),
    ):
        train(model, optimizers, train_inputs, train_targets, steps)
        final_mse = evaluate(model)
        if not 0 <= final_mse < initial_mse:
            raise RuntimeError(f"{name} did not reduce the evaluation loss in this example.")
        print(f"{name} evaluation MSE: {final_mse:.6f}")


if __name__ == "__main__":
    main()
