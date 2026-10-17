(() => {
  const grid = document.querySelector('.masonry-grid');
  if (!grid) return;
  let frame;
  const layout = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const style = getComputedStyle(grid);
      const row = parseFloat(style.gridAutoRows);
      const gap = parseFloat(style.rowGap);
      for (const card of grid.children) {
        card.style.gridRowEnd = `span ${Math.ceil((card.getBoundingClientRect().height + gap) / (row + gap))}`;
      }
    });
  };
  const observer = new ResizeObserver(layout);
  observer.observe(grid);
  for (const card of grid.children) observer.observe(card);
  for (const image of grid.querySelectorAll('img')) image.addEventListener('load', layout);
  layout();
})();
