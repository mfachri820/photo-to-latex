/**
 * Photo -> LaTeX : Google Docs add-on (server side, runs in Apps Script).
 *
 * The sidebar does the heavy lifting in the browser (talks to the model backend,
 * renders the LaTeX with MathJax into a PNG). This file only touches the document.
 *
 * Every inserted equation is an inline image whose alt title is "latex" and whose
 * alt description holds the LaTeX source, so it can be re-loaded and edited later.
 */

var ALT_TITLE = 'latex';

function onOpen(e) {
  DocumentApp.getUi()
    .createAddonMenu()
    .addItem('Photo → LaTeX', 'showSidebar')
    .addToUi();
}

function onInstall(e) {
  onOpen(e);
}

function showSidebar() {
  var html = HtmlService.createHtmlOutputFromFile('Sidebar').setTitle('Photo → LaTeX');
  DocumentApp.getUi().showSidebar(html);
}

/** Diagnostics: runs each kind of Google call separately so we can see which one is refused. */
function selfTest() {
  var out = [];
  function t(name, fn) {
    try { out.push('✓ ' + name + (fn() || '')); }
    catch (e) { out.push('✗ ' + name + ': ' + (e && e.message ? e.message : e)); }
  }
  t('reach script', function () { return ''; });
  t('read document', function () { return ' (' + DocumentApp.getActiveDocument().getBody().getNumChildren() + ' blocks)'; });
  t('user properties', function () { PropertiesService.getUserProperties().getProperty('backendUrl'); });
  t('script properties', function () { PropertiesService.getScriptProperties().getProperty('x'); });
  t('document properties', function () { PropertiesService.getDocumentProperties().getProperty('x'); });
  t('make image blob', function () { Utilities.newBlob(Utilities.base64Decode('iVBORw0KGgo='), 'image/png', 't.png'); });
  return out;
}

/* ------------------------------------------------------------------ settings */

function getSettings() {
  var p = PropertiesService.getUserProperties();
  return {
    backendUrl: p.getProperty('backendUrl') || 'http://localhost:8000',
    apiKey: p.getProperty('apiKey') || '',
    fontPt: Number(p.getProperty('fontPt') || 11),
    enhance: p.getProperty('enhance') !== 'false',
  };
}

function saveSettings(s) {
  var p = PropertiesService.getUserProperties();
  p.setProperties({
    backendUrl: String(s.backendUrl || '').trim().replace(/\/+$/, ''),
    apiKey: String(s.apiKey || '').trim(),
    fontPt: String(Number(s.fontPt) || 11),
    enhance: String(!!s.enhance),
  });
  return getSettings();
}

/* ------------------------------------------------------------------ helpers */

function selectedEquationImage_(doc) {
  var sel = doc.getSelection();
  if (!sel) return null;
  var els = sel.getRangeElements();
  for (var i = 0; i < els.length; i++) {
    var el = els[i].getElement();
    if (el.getType() === DocumentApp.ElementType.INLINE_IMAGE && el.asInlineImage().getAltTitle() === ALT_TITLE) {
      return el.asInlineImage();
    }
  }
  return null;
}

function enclosingParagraph_(el) {
  while (el && el.getType() !== DocumentApp.ElementType.PARAGRAPH && el.getType() !== DocumentApp.ElementType.LIST_ITEM) {
    el = el.getParent();
  }
  return el;
}

function asPara_(el) {
  return el.getType() === DocumentApp.ElementType.LIST_ITEM ? el.asListItem() : el.asParagraph();
}

function isBlank_(para) {
  for (var i = 0; i < para.getNumChildren(); i++) {
    var c = para.getChild(i);
    if (c.getType() !== DocumentApp.ElementType.TEXT || c.asText().getText() !== '') return false;
  }
  return true;
}

function tag_(img, latex, w, h) {
  img.setWidth(Math.max(1, Math.round(w)));
  img.setHeight(Math.max(1, Math.round(h)));
  img.setAltTitle(ALT_TITLE);
  img.setAltDescription(latex);
  return img;
}

/* ------------------------------------------------------------------ called from the sidebar */

/** Returns the LaTeX of the selected equation image, or null. */
function getSelectedEquation() {
  var img = selectedEquationImage_(DocumentApp.getActiveDocument());
  if (!img) return null;
  var p = enclosingParagraph_(img);
  var display = !!p && p.getNumChildren() === 1 && p.getAlignment() === DocumentApp.HorizontalAlignment.CENTER;
  return { latex: img.getAltDescription() || '', display: display };
}

/**
 * Insert (or replace) an equation.
 * @param {string} pngBase64  PNG rendered by MathJax in the sidebar (rendered at 3x for sharpness)
 * @param {string} latex      LaTeX source, stored in the image alt text
 * @param {number} w,h        display size in px
 * @param {boolean} display   true = centered on its own line, false = inline at the cursor
 */
function insertEquation(pngBase64, latex, w, h, display) {
  var doc = DocumentApp.getActiveDocument();
  var blob = Utilities.newBlob(Utilities.base64Decode(pngBase64), 'image/png', 'equation.png');

  // 1) An equation image is selected -> replace it in place.
  var old = selectedEquationImage_(doc);
  if (old) {
    var parent = asPara_(old.getParent());
    var idx = parent.getChildIndex(old);
    tag_(parent.insertInlineImage(idx, blob), latex, w, h);
    old.removeFromParent();
    return 'replaced';
  }

  // 2) Find where the user is.
  var pos = doc.getCursor();
  if (!pos) {
    var sel = doc.getSelection();
    if (sel) {
      var els = sel.getRangeElements();
      var last = els[els.length - 1];
      var el = last.getElement();
      if (last.isPartial() && el.getType() === DocumentApp.ElementType.TEXT) {
        pos = doc.newPosition(el, last.getEndOffsetInclusive() + 1);
      } else {
        var para = enclosingParagraph_(el);
        if (para) pos = doc.newPosition(para, para.getNumChildren());
      }
    }
  }

  var body = doc.getBody();

  if (display) {
    // Own centered paragraph right after the current one.
    var newPara;
    var cur = pos ? enclosingParagraph_(pos.getElement()) : null;
    if (cur && cur.getParent().getType() === DocumentApp.ElementType.BODY_SECTION) {
      var at = body.getChildIndex(cur);
      // If the current paragraph is empty, use it instead of leaving a blank line.
      if (cur.getType() === DocumentApp.ElementType.PARAGRAPH && isBlank_(cur.asParagraph())) {
        newPara = cur.asParagraph();
      } else {
        newPara = body.insertParagraph(at + 1, '');
      }
    } else {
      newPara = body.appendParagraph('');
    }
    newPara.setAlignment(DocumentApp.HorizontalAlignment.CENTER);
    var dimg = tag_(newPara.appendInlineImage(blob), latex, w, h);
    // Put the cursor on a fresh line after the equation so typing continues naturally.
    var nextIdx = body.getChildIndex(newPara) + 1;
    var after = nextIdx < body.getNumChildren() ? body.getChild(nextIdx) : null;
    if (!after || after.getType() !== DocumentApp.ElementType.PARAGRAPH) {
      after = body.insertParagraph(nextIdx, '');
    }
    after.asParagraph().setAlignment(DocumentApp.HorizontalAlignment.LEFT);
    doc.setCursor(doc.newPosition(after, 0));
    return 'inserted';
  }

  // Inline.
  var iimg = pos ? pos.insertInlineImage(blob) : null;
  if (!iimg) {
    // Cursor somewhere an image can't go (or no cursor) -> append at the end.
    iimg = body.appendParagraph('').appendInlineImage(blob);
  }
  tag_(iimg, latex, w, h);
  try {
    var p = iimg.getParent();
    doc.setCursor(doc.newPosition(p, p.getChildIndex(iimg) + 1));
  } catch (err) { /* cursor placement is best-effort */ }
  return 'inserted';
}

/** Fallback: insert the raw LaTeX as text (e.g. for docs that will be exported to .tex). */
function insertLatexText(latex, display) {
  var doc = DocumentApp.getActiveDocument();
  var text = display ? '$$' + latex + '$$' : '$' + latex + '$';
  var pos = doc.getCursor();
  if (pos && pos.insertText(text)) return 'inserted';
  doc.getBody().appendParagraph(text);
  return 'inserted';
}
