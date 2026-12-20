import React, { useEffect, useRef } from 'react';

// The same source coordinates sample both textures. Near (white) pixels
// travel further than distant ones, tapering to zero at the image borders.
const vertex = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const fragment = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform sampler2D art;
uniform sampler2D depthMap;
uniform vec2 offset;
void main() {
  float nearWeight = texture(depthMap, uv).r;
  vec2 edge = smoothstep(vec2(0.0), vec2(0.06), min(uv, 1.0 - uv));
  color = texture(art, uv - offset * edge * nearWeight);
}`;

function createRenderer(canvas: HTMLCanvasElement, art: HTMLImageElement, map: HTMLImageElement) {
  const gl = canvas.getContext('webgl2', { antialias: false, depth: false });
  if (!gl) return null;
  const program = gl.createProgram();
  if (!program) return null;
  const textures: WebGLTexture[] = [];
  const dispose = () => {
    textures.forEach((texture) => gl.deleteTexture(texture));
    gl.deleteProgram(program);
  };
  try {
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(type);
      if (!shader) throw new Error('Shader unavailable');
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('Shader link failed');
    gl.useProgram(program);
    [art, map].forEach((image, index) => {
      const texture = gl.createTexture();
      if (!texture) throw new Error('Texture unavailable');
      textures.push(texture);
      gl.activeTexture(gl.TEXTURE0 + index);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.uniform1i(gl.getUniformLocation(program, index ? 'depthMap' : 'art'), index);
    });
    if (gl.getError() !== gl.NO_ERROR) throw new Error('Texture upload failed');
    const offset = gl.getUniformLocation(program, 'offset');
    return {
      dispose,
      draw(x: number, y: number) {
        gl.uniform2f(offset, x * 0.009, y * 0.006);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  } catch {
    // A cross-origin image may display normally but disallow texture access.
    dispose();
    return null;
  }
}

export default function DepthParallax({ background, depth }: { background: string; depth: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const stage = canvas?.parentElement?.parentElement;
    if (!canvas || !stage || !window.matchMedia) return;
    const motion = window.matchMedia('(prefers-reduced-motion: no-preference) and (pointer: fine)');
    let renderer: ReturnType<typeof createRenderer> = null;
    let frame = 0;
    const stop = () => {
      cancelAnimationFrame(frame);
      canvas.style.opacity = '0';
    };
    const reset = () => {
      stop();
      renderer?.dispose();
      renderer = null;
    };
    const move = (event: PointerEvent) => {
      if (!renderer || event.pointerType === 'touch') return;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const rect = stage.getBoundingClientRect();
        if (!rect.width || !rect.height || !renderer) return;
        renderer.draw(2 * (event.clientX - rect.left) / rect.width - 1,
          2 * (event.clientY - rect.top) / rect.height - 1);
        canvas.style.opacity = '1';
      });
    };
    const art = canvas.parentElement?.querySelector('img');
    const map = new Image();
    const prepare = () => {
      if (!motion.matches || !art?.naturalWidth || !map.naturalWidth || renderer
        || art.naturalWidth !== map.naturalWidth || art.naturalHeight !== map.naturalHeight
        || Math.max(art.naturalWidth, art.naturalHeight) > 4096) return;
      const scale = Math.min(1, 1920 / Math.max(art.naturalWidth, art.naturalHeight));
      canvas.width = Math.round(art.naturalWidth * scale);
      canvas.height = Math.round(art.naturalHeight * scale);
      renderer = createRenderer(canvas, art, map);
    };
    const sync = () => {
      if (!motion.matches) reset();
      else if (!map.src) map.src = depth;
      else prepare();
    };
    art?.addEventListener('load', prepare);
    map.onload = prepare;
    motion.addEventListener('change', sync);
    canvas.addEventListener('webglcontextlost', reset);
    stage.addEventListener('pointermove', move);
    stage.addEventListener('pointerleave', stop);
    sync();
    return () => {
      reset();
      map.onload = null;
      art?.removeEventListener('load', prepare);
      motion.removeEventListener('change', sync);
      canvas.removeEventListener('webglcontextlost', reset);
      stage.removeEventListener('pointermove', move);
      stage.removeEventListener('pointerleave', stop);
    };
  }, [background, depth]);
  return <canvas ref={ref} aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-0 motion-safe:transition-opacity" />;
}
