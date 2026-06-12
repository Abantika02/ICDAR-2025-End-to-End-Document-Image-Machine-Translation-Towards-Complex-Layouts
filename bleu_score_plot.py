import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# -------------------------
# Data (from your LaTeX tables)
# -------------------------
systems_long = [
    "TrOCR→MarianMT",
    "Mistral OCR→MarianMT",
    "LM3-T5-V1→MarianMT",
    "LM3-T5-V2→MarianMT",
    "Gemma-3→MarianMT",
    "Pixtral (direct, 0-shot)",
    "Pixtral (few-shot)→MarianMT",
    "Pixtral (FT 100ep)→MarianMT",
    "DeepSeek-OCR-2 (direct, 2-pass)",
    "DeepSeek-OCR-2→MarianMT",
]

# Shortened model names (updated as requested)
systems = [
    "TrOCR→MT",
    "Mistral OCR→MT",
    "LM3-T5-V1→MT",
    "LM3-T5-V2→MT",
    "Gemma3→MT",
    "Pixtral-ZS (direct)",
    "Pixtral-FS→MT",
    "Pixtral-FT100→MT",
    "DeepSeek-OCR2 (direct)",
    "DeepSeek-OCR2→MT",
]

reorder_bleu = np.array([
    0.3054, 0.4832, 0.6060, 0.8092, 0.7178,
    np.nan,
    0.5536, 0.6336, 0.6429, 0.6429
], dtype=float)

translation_bleu = np.array([
    0.1946, 0.2393, 0.2766, 0.3627, 0.3225,
    np.nan,
    0.2894, 0.3037,
    np.nan,
    0.3023
], dtype=float)

direct_bleu = np.array([
    np.nan, np.nan, np.nan, np.nan, np.nan,
    0.2928,
    np.nan, np.nan,
    0.0275,
    np.nan
], dtype=float)

# -------------------------
# Plot (x = model name, y = BLEU)
# -------------------------
x = np.arange(len(systems))

fig = plt.figure(figsize=(14, 5))
ax = plt.gca()

mask_r = ~np.isnan(reorder_bleu)
mask_t = ~np.isnan(translation_bleu)
mask_d = ~np.isnan(direct_bleu)

# Scatter series (keep defaults)
ax.scatter(x[mask_r], reorder_bleu[mask_r], marker='o', label='Reorder BLEU (EN)')
ax.scatter(x[mask_t], translation_bleu[mask_t], marker='s', label='Translation BLEU (ZH)')
ax.scatter(x[mask_d], direct_bleu[mask_d], marker='^', label='Direct BLEU (image→ZH)')

# Grid (requested)
ax.grid(True, axis='y', alpha=0.35)

ax.set_xticks(x)
ax.set_xticklabels(systems, rotation=35, ha='right')
ax.set_ylabel("BLEU")
ax.set_xlabel("Model")

# -------------------------
# Best lines (dotted, different colors)
# -------------------------
best_trans_idx = int(np.nanargmax(translation_bleu))
best_reord_idx = int(np.nanargmax(reorder_bleu))

best_trans_val = float(translation_bleu[best_trans_idx])
best_reord_val = float(reorder_bleu[best_reord_idx])

best_trans_name = systems[best_trans_idx]
best_reord_name = systems[best_reord_idx]

# Use different dotted patterns so they remain distinguishable even if values match
ax.axhline(best_trans_val, linestyle=(0, (1, 1)), linewidth=1.8, color='tab:red')
ax.axhline(best_reord_val, linestyle=(0, (1, 2)), linewidth=1.8, color='tab:blue')

ax.set_ylim(0, 0.85)

# -------------------------
# Legends on the right:
# 1) Main legend (metrics)
# 2) Box below it for "best" dotted lines with model name
# -------------------------
legend1 = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.27), frameon=True, title="Metric")
ax.add_artist(legend1)

best_handles = [
    Line2D([0], [0], color='tab:red', linestyle=(0, (1, 1)), linewidth=2,
           label=f"Best Translation: {best_trans_name} ({best_trans_val:.4f})"),
    Line2D([0], [0], color='tab:blue', linestyle=(0, (1, 2)), linewidth=2,
           label=f"Best Reorder: {best_reord_name} ({best_reord_val:.4f})"),
]
ax.legend(handles=best_handles, loc='center left', bbox_to_anchor=(1.02, 0.27),
          frameon=True, title="Best Model")

plt.tight_layout()

# Save as PNG + SVG
plt.savefig("bleu_score_scatter.png", dpi=300, bbox_inches="tight")
plt.savefig("bleu_score_scatter.svg", bbox_inches="tight")
plt.show()