/**
 * One hue per archetype, used everywhere that archetype appears: the profile bars, its
 * remix slider, and its contribution in a score breakdown. Following a single taste
 * across three views is the point of the archetype model, and colour is what makes it
 * possible without re-reading labels.
 *
 * Chosen to stay distinguishable on a dark background and in common colour-vision
 * deficiencies; each is also paired with its label, never used alone to carry meaning.
 */
export const ARCHETYPE_COLOURS = [
  "#6EC1FF", // sky
  "#FFB454", // amber
  "#7BE0A8", // mint
  "#C792EA", // violet
  "#FF8A8A", // coral
  "#E8D44D", // citron
  "#8FD6D6", // teal      (spare, if a run uses K > 6)
  "#F2A2D0", // rose      (spare)
];

export const colourOf = (archetype: number) =>
  ARCHETYPE_COLOURS[archetype % ARCHETYPE_COLOURS.length];
