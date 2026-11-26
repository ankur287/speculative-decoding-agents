# Image prompts for "Speculative Decoding Makes Tool Calls Faster. Agents Are a Different Story."

The header (`figures/header.png`) is drawn with Python by `make_header.py` (not AI), and the five data figures are real plots from the experiments, so leave those as they are. The prompts below are for AI-generated illustrations inside the article: one opening scene (pick one of three options) and two concept illustrations. Image models are bad at rendering text, so both prompts ask for no text. Add any labels yourself afterwards (Figma, Keynote, Excalidraw).

Both prompts use the header's palette (dark navy, amber, teal, coral, slate) so the article looks consistent.

TDS requires a credit under every image. For generated images, use something like: *AI-generated image by the author.*

## 0. Opening scene (pick one of three), for right after the introduction

Save the one you pick as `figures/opening.png`, landscape 16:9, at least 1600 × 900. Place it at the end of the introduction, before "How a draft model saves time". These three use a cinematic, storybook 3D style (like the ToolRet opening image) rather than the flat style of the two diagrams below, so they work as a mood-setting picture.

### Option A: the eager helper

> Cinematic 3D animated-film still, warm and slightly melancholic, deep blue night palette with warm amber lamp light. A large, boxy, friendly robot sits hunched at a wooden desk, almost hidden behind a towering, teetering stack of paper documents that rises far above its head and nearly out of frame; it is reading the bottom pages by the light of a small desk lamp. On the desk in front of it stands a tiny, eager robot about the size of a coffee mug, on tiptoes, holding up a row of small glowing amber cards toward the big robot as if offering to finish its sentence. The big robot has not looked up from the pile. Soft volumetric light, shallow depth of field, rich detail on the paper stack, the small robot lit warmly. No text, no letters, no numbers, no logos, no screens with writing.

Reads as: a small helper can speed up the writing, but the big model's real job here is the reading. That is the article's main result for long agent contexts.

Caption: *The draft model offers to finish the sentence. The target is still reading. AI-generated image by the author.*

### Option B: the relay runners

> Cinematic 3D animated-film still, deep blue twilight palette with glowing amber and teal accents. A small, fast robot sprints ahead along a narrow elevated track, laying a path of square glowing amber tiles in front of it as it runs. Behind it, a much larger, heavier robot follows, stepping onto the tiles; the first four tiles under its feet glow teal, and the fifth has cracked and dimmed to a dull red. Behind both of them, the track emerges from the mouth of an enormous tunnel made entirely of stacked paper documents, stretching far into the distance, much longer than the short stretch of tiles ahead. Dynamic low camera angle, sense of speed for the small robot and weight for the large one, soft fog, volumetric light. No text, no letters, no numbers, no logos.

Reads as: the draft runs ahead and the target verifies its guesses, but most of the journey was the long tunnel of context it had to get through first.

Caption: *The draft model runs ahead and lays down guesses; the target keeps the ones it agrees with. Most of the trip was the tunnel. AI-generated image by the author.*

### Option C: the typewriter and the library

> Cinematic 3D animated-film still, warm library interior at night, deep blue shadows and warm amber lamplight. In the center of a vast, towering library whose shelves of open books and loose papers rise out of sight, a large old-fashioned robot sits at a vintage typewriter, about to type a single short line on a small card. Perched on the typewriter's carriage, a tiny robot is busily pre-typing the next few characters onto a narrow strip of glowing amber paper that curls toward the big robot. Most of the scene is the overwhelming library around them; the card being typed is tiny by comparison. Soft dust in the light beams, shallow depth of field, rich warm detail. No text, no letters, no numbers, no logos, no readable writing on any paper.

Reads as: the answer is short and the reading is enormous; the small helper only speeds up the typing.

Caption: *The answer is one short line. The context is a library. AI-generated image by the author.*

## 1. The draft and the verifier (for "How a draft model saves time")

Save as `figures/draft_verify.png`, landscape, at least 1600 × 900. Place it after the first paragraph of the section, before the code block.

> Minimal editorial illustration, flat vector style, dark navy background. A small, quick figure kneels on the left, rapidly laying a row of five square amber tiles on the ground in front of it. Behind it, a much larger, calm figure walks along the row, stepping onto the first three tiles, which glow softly. The large figure holds the fourth tile, lifted off the ground and outlined in coral, set aside because it does not fit, and has placed one teal tile of its own in its place. The fifth amber tile lies unused. Thin precise lines, generous negative space, subtle grain texture. Calm, technical, magazine-cover feel. No text, no letters, no numbers, no logos, no robots, no glowing brains.

The small figure is the draft model guessing k tokens. The large figure is the target verifying them in one pass: it keeps the first three, rejects the fourth, adds its own token, and the guess after the rejection is wasted.

Caption: *A small draft model lays down guesses; the target checks them in one pass, keeps the ones it agrees with and replaces the first wrong one with its own token. AI-generated image by the author.*

## 2. Re-reading the whole context (for "Experiment 2: what if the agent reuses its cache?")

Save as `figures/cache_reread.png`, landscape, at least 1600 × 900. Place it after the first paragraph of the section.

> Minimal editorial illustration, flat vector style, dark navy background, split into two side-by-side panels with a thin vertical divider. Left panel: a small figure at a desk faces a towering stack of slate-gray paper sheets that reaches nearly to the top of the frame, reading from the very bottom sheet upward, while a single small amber card waits unwritten on the desk. Right panel: the same figure at the same desk and the same tall stack, but the stack is dimmed and wrapped by a thin teal ribbon, and only one fresh sheet on top is lit; the figure is already writing on the amber card. Thin precise lines, generous negative space, subtle grain texture. Calm, technical, magazine-cover feel. No text, no letters, no numbers, no logos, no robots, no glowing brains.

Left is an agent step without the prompt cache: the model re-reads its whole 4,000-token context (77% of the step) before writing a short answer. Right is the same step with the cache: the old context is reused and only the newest tool result is read, so writing dominates again and speculation pays.

Caption: *Without a prompt cache, every agent step re-reads its whole history before writing a short answer. With the cache, only the newest tool result is read. AI-generated image by the author.*
