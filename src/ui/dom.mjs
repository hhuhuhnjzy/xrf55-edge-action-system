export const byId = id => document.getElementById(id);

export function node(tag, className = '', text = null) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== null) element.textContent = text;
  return element;
}

export function option(value, text) {
  const result = node('option', '', text);
  result.value = value;
  return result;
}

export const percent = (value, digits = 1) =>
  value === null ? '—' : (100 * value).toFixed(digits) + '%';
export const points = (value, digits = 2) => (100 * value).toFixed(digits);
export const kib = value => (value / 1024).toFixed(1) + ' KiB';
export const millis = value => value.toFixed(3) + ' ms';

export function table(headers, rows, {className = '', cell} = {}) {
  const element = node('table', className);
  const head = element.createTHead().insertRow();
  for (const text of headers) {
    const heading = node('th', '', text);
    heading.scope = 'col';
    head.append(heading);
  }
  const body = element.createTBody();
  for (const [index, record] of rows.entries()) {
    const row = body.insertRow();
    const label = node('th', '', record[0]);
    label.scope = 'row';
    row.append(label);
    for (let column = 1; column < record.length; column++) {
      const result = node('td', '', record[column]);
      if (cell) cell(result, index, column - 1);
      row.append(result);
    }
  }
  return element;
}

export function downloadJson(name, data) {
  const blob = new Blob([JSON.stringify(data, null, 2) + '\n'], {type:'application/json'});
  const url = URL.createObjectURL(blob);
  const link = node('a');
  link.href = url;
  link.download = name;
  link.hidden = true;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
