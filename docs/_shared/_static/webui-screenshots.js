(() => {
  const dialog = document.querySelector('dialog.evalscope-screenshot');
  if (!dialog?.showModal) return;

  const preview = dialog.querySelector('img');
  const label = dialog.getAttribute('aria-label');
  for (const image of document.querySelectorAll('#content img[src*="/doc/webui/"], #content img.evalscope-zoomable')) {
    if (image.closest('a, button')) continue;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'evalscope-zoom';
    button.setAttribute('aria-haspopup', 'dialog');
    button.setAttribute('aria-label', label + ' · ' + image.alt);
    image.replaceWith(button);
    button.append(image);
    button.addEventListener('click', () => {
      preview.src = image.src;
      preview.alt = image.alt;
      dialog.showModal();
    });
  }

  dialog.addEventListener('click', (event) => {
    if (event.target === dialog || event.target === preview) dialog.close();
  });
})();
