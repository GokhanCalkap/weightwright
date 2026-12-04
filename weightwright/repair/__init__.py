"""Editor-driven fine-tune repair on the M6 Llama material (dev exploration before an E4 prereg).

- ``candidate``: evaluate one repaired model on the pilot's dev items (GSM8K test half A, IFEval dev) and compare it,
  item by item, with the base, the fine-tune and the five merges of the pilot run (dev, not evidence).
- ``workspace``: build the editor's workspace (brief, data, helper scripts, candidate budget).
- ``cli``: ``ww repair eval|workspace|budget``.
"""
