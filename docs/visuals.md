# Visual index

The figures are generated from the latest 500-episode Isaac Sim benchmark.

| Figure | What it communicates |
|---|---|
| [`task-success-rate.svg`](../figures/task-success-rate.svg) | Task success rates and 95% confidence intervals |
| [`failure-breakdown-by-task.svg`](../figures/failure-breakdown-by-task.svg) | Success and failure composition for each Task |
| [`task-metric-heatmap.svg`](../figures/task-metric-heatmap.svg) | Success, IK, timeout, spatial-error, height, and step diagnostics |
| [`xy-error-vs-success.svg`](../figures/xy-error-vs-success.svg) | Task-average spatial error versus success rate |
| [`camera-contract-comparison.png`](../figures/camera-contract-comparison.png) | LIBERO reference, Isaac raw RGB, and OpenVLA-sent RGB |

## Mermaid diagrams

The Markdown reports contain three Mermaid views:

1. end-to-end system architecture;
2. episode control state machine;
3. episode artifact/data lineage.

These diagrams are intentionally separate from the numerical plots: the plots
show what happened, while Mermaid shows how data and control move through the
system.

## Embedding examples

```markdown
![Task success rate](../figures/task-success-rate.svg)
![Failure breakdown](../figures/failure-breakdown-by-task.svg)
![Camera contract](../figures/camera-contract-comparison.png)
```

Keep `docs/` and `figures/` at the same repository level so the relative links
remain valid.
