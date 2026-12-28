/*
 * Mermaid 다이어그램을 블로그의 '키티 핑크' 색과 Pretendard 글꼴에 맞춘다.
 *
 * Chirpy 테마는 mermaid.initialize({ theme: 'default' | 'dark' })만 부른다.
 * 이 파일은 그 함수를 감싸서, 테마가 넘긴 밝기(light/dark)에 맞는 블로그 팔레트로 바꿔 넣는다.
 * 다크 모드로 바꿀 때도 테마가 같은 함수를 다시 부르므로 색이 함께 바뀐다.
 *
 * _includes/metadata-hook.html에서 defer로 불러온다. defer 스크립트는 문서 순서대로 실행되므로
 * mermaid 본체와 테마 스크립트(post.min.js)가 실행된 뒤, 다이어그램을 그리기(window load) 전에 실행된다.
 */
(function () {
  if (typeof window.mermaid === 'undefined' || typeof window.mermaid.initialize !== 'function') {
    return;
  }

  var FONT = "'Pretendard Variable', Pretendard, -apple-system, BlinkMacSystemFont, system-ui, 'Apple SD Gothic Neo', sans-serif";

  var PALETTE = {
    light: {
      background: '#ffffff',
      primaryColor: '#fff1f4',
      primaryBorderColor: '#ec8ea5',
      primaryTextColor: '#2d1a20',
      secondaryColor: '#fde4ea',
      secondaryBorderColor: '#ec8ea5',
      secondaryTextColor: '#2d1a20',
      tertiaryColor: '#fffbfc',
      tertiaryBorderColor: '#fbd5de',
      tertiaryTextColor: '#2d1a20',
      lineColor: '#b8687d',
      textColor: '#2d1a20',
      mainBkg: '#fff1f4',
      nodeBorder: '#ec8ea5',
      clusterBkg: '#fffbfc',
      clusterBorder: '#fbd5de',
      edgeLabelBackground: '#ffffff',
      titleColor: '#9f1239'
    },
    dark: {
      background: '#1e1e1e',
      primaryColor: '#2c2125',
      primaryBorderColor: '#b04a62',
      primaryTextColor: '#f5e6ea',
      secondaryColor: '#3a2a30',
      secondaryBorderColor: '#b04a62',
      secondaryTextColor: '#f5e6ea',
      tertiaryColor: '#241d20',
      tertiaryBorderColor: '#4a333b',
      tertiaryTextColor: '#f5e6ea',
      lineColor: '#b07a88',
      textColor: '#f5e6ea',
      mainBkg: '#2c2125',
      nodeBorder: '#b04a62',
      clusterBkg: '#241d20',
      clusterBorder: '#4a333b',
      edgeLabelBackground: '#1e1e1e',
      titleColor: '#fda4af'
    }
  };

  function build(requested) {
    var mode = requested && requested.theme === 'dark' ? 'dark' : 'light';
    var vars = Object.assign({ fontFamily: FONT, fontSize: '15px', darkMode: mode === 'dark' }, PALETTE[mode]);
    return {
      startOnLoad: true,
      theme: 'base',
      fontFamily: FONT,
      themeVariables: vars,
      flowchart: {
        htmlLabels: true,
        curve: 'basis',
        padding: 14,
        nodeSpacing: 30,
        rankSpacing: 40,
        diagramPadding: 12,
        useMaxWidth: true
      }
    };
  }

  var original = window.mermaid.initialize.bind(window.mermaid);
  window.mermaid.initialize = function (config) {
    return original(build(config));
  };

  var dark = document.documentElement.getAttribute('data-bs-theme') === 'dark' ||
    (!document.documentElement.getAttribute('data-bs-theme') &&
      window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  window.mermaid.initialize({ theme: dark ? 'dark' : 'default' });
})();
