import React, { useEffect, useMemo, useRef, useState } from "react";
import { useAnimationFrame } from "./engine/useAnimationFrame";
import { loadEffect } from "./engine/registry";
import type { SplashEffect } from "./engine/types";

interface SplashCanvasProps {
  effectName: string;
  effectConfig?: Record<string, unknown>;
  active: boolean;
}

const resolveTokenColor = (tokenName: string, fallbackRgb: string): string => {
  if (typeof window === "undefined") return fallbackRgb;
  const tokenValue = getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
  return tokenValue ? `rgb(${tokenValue})` : fallbackRgb;
};

/**
 * Canvas element that loads and runs a single splash effect.
 * Fills its parent container and runs a RAF animation loop.
 */
const SplashCanvas: React.FC<SplashCanvasProps> = ({ effectName, effectConfig, active }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const effectRef = useRef<SplashEffect | null>(null);
  const [ready, setReady] = useState(false);
  const canvasBackgroundColor = useMemo(
    () => resolveTokenColor("--color-bg", "rgb(0 0 0)"),
    []
  );

  useEffect(() => {
    let cancelled = false;
    let stopObserving: (() => void) | undefined;
    loadEffect(effectName).then((effect) => {
      const canvas = canvasRef.current;
      const parent = canvas?.parentElement;
      const ctx = canvas?.getContext("2d");
      if (cancelled || !effect || !canvas || !parent || !ctx) return;

      let initialized = false;
      const resize = () => {
        const rect = parent.getBoundingClientRect();
        const width = Math.round(rect.width);
        const height = Math.round(rect.height);
        if (initialized && canvas.width === width && canvas.height === height) return;
        if (initialized) effect.dispose();
        canvas.width = width;
        canvas.height = height;
        effect.init(ctx, width, height, effectConfig);
        initialized = true;
      };
      effectRef.current = effect;
      resize();
      if (typeof ResizeObserver === "function") {
        const observer = new ResizeObserver(resize);
        observer.observe(parent);
        stopObserving = () => observer.disconnect();
      } else {
        window.addEventListener("resize", resize);
        stopObserving = () => window.removeEventListener("resize", resize);
      }
      setReady(true);
    });
    return () => {
      cancelled = true;
      stopObserving?.();
      effectRef.current?.dispose();
      effectRef.current = null;
      setReady(false);
    };
  }, [effectName, effectConfig]);

  // Animation loop
  useAnimationFrame((elapsed, dt) => {
    const effect = effectRef.current;
    const canvas = canvasRef.current;
    if (!effect || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Clear
    ctx.fillStyle = canvasBackgroundColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    effect.update(elapsed, dt);
    effect.render(ctx);
  }, active && ready);

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        display: "block",
      }}
    />
  );
};

export default SplashCanvas;
