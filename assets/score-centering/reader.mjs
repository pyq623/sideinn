const article = document.getElementById('document');
let resizeObserver;
function mountLab() {
  const link = article.querySelector('a[href="../assets/score-centering/lab.html"]');
  if (!link || link.closest('.score-lab')) return;
  resizeObserver?.disconnect();
  const figure = document.createElement('figure');
  figure.className = 'note-figure score-lab';
  const frame = document.createElement('iframe');
  frame.title = 'Score Centering：双 token 漂移实验';
  frame.src = link.getAttribute('href');
  frame.loading = 'lazy';
  frame.addEventListener('load', () => {
    const root = frame.contentDocument?.getElementById('lab');
    if (!root) return;
    const resize = () => { frame.style.height = Math.ceil(root.getBoundingClientRect().height + 8) + 'px'; };
    resize();
    resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(root);
  });
  const caption = document.createElement('figcaption');
  const paragraph = link.parentElement;
  link.target = '_blank';
  link.rel = 'noopener';
  caption.append(link);
  figure.append(frame, caption);
  paragraph.replaceWith(figure);
}
new MutationObserver(mountLab).observe(article, {childList:true});
mountLab();
