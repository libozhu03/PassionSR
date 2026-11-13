document.querySelectorAll('.comparison-card').forEach(card => {
  const slider = card.querySelector('.comparison-slider');
  const comparison = card.querySelector('.image-comparison');

  slider.addEventListener('input', () => {
    comparison.style.setProperty('--split', `${slider.value}%`);
    slider.setAttribute('aria-valuetext', `${slider.value}% input visible`);
  });
});
