import { POINTS, wrapPhase } from '#rfid';

const tags = [
  {index: 3, color:'#008575'},
  {index: 10, color:'#4b6db8'},
  {index: 18, color:'#ad5a38'},
];
const lengthMs = 5000;

function seriesFor(clip) {
  return tags.map(({index,color}) => {
    const values = new Float64Array(POINTS);
    const start = index * POINTS;
    for (let t = 1; t < POINTS; t++) {
      values[t] = values[t-1] + wrapPhase(clip.phase[start+t] - clip.phase[start+t-1]);
    }
    return {values,color};
  });
}

export class PhasePlayer {
  #canvas;
  #control;
  #readout;
  #button;
  #traces = [];
  #frame = 0;
  #offset = 0;

  constructor(canvas, control, readout, button) {
    this.#canvas = canvas;
    this.#control = control;
    this.#readout = readout;
    this.#button = button;
    new ResizeObserver(() => this.draw()).observe(canvas);
    control.addEventListener('input', () => {
      this.pause();
      this.#seek(Number(control.value));
    });
    button.addEventListener('click', () => this.#frame ? this.pause() : this.play());
  }

  setClip(clip) {
    this.pause();
    this.#traces = seriesFor(clip);
    this.#seek(0);
  }

  pause() {
    if (this.#frame) cancelAnimationFrame(this.#frame);
    this.#frame = 0;
    this.#button.textContent = this.#offset > 0 && this.#offset < lengthMs ? '继续回放' : '播放 5 秒';
  }

  #seek(time) {
    this.#offset = Math.max(0, Math.min(lengthMs, time));
    this.#control.value = String(this.#offset);
    this.#readout.value = (this.#offset / 1000).toFixed(2) + ' s';
    this.draw();
  }

  play() {
    if (!this.#traces.length) return;
    const origin = this.#offset >= lengthMs ? 0 : this.#offset;
    const start = performance.now() - origin;
    this.#button.textContent = '暂停';
    const advance = now => {
      this.#seek(now - start);
      if (this.#offset < lengthMs) this.#frame = requestAnimationFrame(advance);
      else this.pause();
    };
    this.#frame = requestAnimationFrame(advance);
  }

  draw() {
    const width = this.#canvas.clientWidth;
    const height = this.#canvas.clientHeight;
    if (!width || !height || !this.#traces.length) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const bufferWidth = Math.round(width * ratio);
    const bufferHeight = Math.round(height * ratio);
    if (this.#canvas.width !== bufferWidth || this.#canvas.height !== bufferHeight) {
      this.#canvas.width = bufferWidth;
      this.#canvas.height = bufferHeight;
    }
    const ctx = this.#canvas.getContext('2d');
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,width,height);
    const left = 48, top = 19, right = width - 12, bottom = height - 31;
    const extent = Math.max(.5, Math.ceil(Math.max(...this.#traces.flatMap(trace => Array.from(trace.values, Math.abs))) * 2) / 2);
    const x = fraction => left + fraction * (right-left);
    const y = value => top + (extent-value)/(2*extent)*(bottom-top);
    ctx.fillStyle='#f8fafc';
    ctx.fillRect(left, top, right-left, bottom-top);
    ctx.strokeStyle='#d8e4ef';
    ctx.fillStyle='#567089';
    ctx.font='11px sans-serif';
    ctx.lineWidth=1;
    for (let second=0; second<=5; second++) {
      const pos=x(second/5);
      ctx.beginPath();
      ctx.moveTo(pos,top);
      ctx.lineTo(pos,bottom);
      ctx.stroke();
      ctx.textAlign=second===0?'left':second===5?'right':'center';
      ctx.fillText(second+' s',pos,bottom+18);
    }
    for (const amplitude of [extent,0,-extent]) {
      const pos=y(amplitude);
      ctx.beginPath();
      ctx.moveTo(left,pos);
      ctx.lineTo(right,pos);
      ctx.stroke();
      ctx.textAlign='right';
      ctx.fillText(amplitude.toFixed(1),left-8,pos+3);
    }
    ctx.textAlign='left';
    ctx.fillText('相对相位 (rad)',left,12);
    for (const {values,color} of this.#traces) {
      ctx.beginPath();
      ctx.strokeStyle=color;
      ctx.lineWidth=1.8;
      for (let t=0;t<values.length;t++) {
        const px=x(t/(values.length-1)), py=y(values[t]);
        if (t===0) ctx.moveTo(px,py);
        else ctx.lineTo(px,py);
      }
      ctx.stroke();
    }
    if (this.#offset>0) {
      const playhead=x(this.#offset/lengthMs);
      ctx.strokeStyle='#103651';
      ctx.lineWidth=1.5;
      ctx.beginPath();
      ctx.moveTo(playhead,top);
      ctx.lineTo(playhead,bottom);
      ctx.stroke();
    }
  }
}
