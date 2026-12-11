/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  Home,
  RotateCcw,
  Video,
  VideoOff,
  Volume2,
  VolumeX,
} from 'lucide-react';

// ============================================================================
// 1. TYPES, CONSTANTS & PROGRESSION CONFIGURATION
// ============================================================================

type GamePhase = 'title' | 'playing' | 'round_clear' | 'game_over';

type TargetMotion = 'static' | 'horizontal' | 'vertical';

interface TargetBlueprint {
  x: number;
  z: number; // positive distance in meters downrange
  baseY: number; // height of target center above ground
  radius: number;
  motion: TargetMotion;
  amplitude: number;
  speed: number;
  phase: number;
}

interface RoundConfig {
  round: number;
  title: string;
  arrows: number;
  windMin: number;
  windMax: number;
  headwindFactor: number;
  gustStrength: number;
  previewSeconds: number;
  targets: TargetBlueprint[];
}

interface ShotFeedback {
  id: number;
  label: string;
  points: number;
  detail: string;
  tone: 'gold' | 'hit' | 'muted' | 'miss';
}

interface HudSnapshot {
  phase: GamePhase;
  round: number;
  roundTitle: string;
  nextRoundTitle: string;
  score: number;
  bestScore: number;
  lastRunScore: number | null;
  arrowsLeft: number;
  arrowsTotal: number;
  targetsHit: number;
  targetsTotal: number;
  shotsFired: number;
  shotsLanded: number;
  roundBonus: number;
  windX: number;
  windZ: number;
  windSpeed: number;
  windLabel: string;
  elevationDeg: number;
  azimuthDeg: number;
  drawPower: number;
  isDrawing: boolean;
  guideEnabled: boolean;
  followCam: boolean;
  muted: boolean;
  fatigue: number;
  inFlight: boolean;
}

interface TargetEntity {
  id: number;
  blueprint: TargetBlueprint;
  anchorGroup: THREE.Group;
  railGroup: THREE.Group;
  buttGroup: THREE.Group;
  flagPivot: THREE.Group;
  flagMat: THREE.MeshStandardMaterial;
  ringPulseMesh: THREE.Mesh;
  ringPulseMat: THREE.MeshBasicMaterial;
  ringPulseAge: number;
  hit: boolean;
  hitCount: number;
  currentX: number;
  currentY: number;
  currentZ: number;
  recoil: number;
  recoilVel: number;
}

interface ArrowEntity {
  group: THREE.Group;
  shaftGroup: THREE.Group;
  pos: THREE.Vector3;
  prevPos: THREE.Vector3;
  vel: THREE.Vector3;
  state: 'flying' | 'stuck' | 'expired';
  flightTime: number;
  wobbleAmp: number;
  wobblePhase: number;
  wobbleAxisX: number;
  wobbleAxisY: number;
  trailLine: THREE.Line;
  trailMat: THREE.LineBasicMaterial;
  trailPositions: Float32Array;
  trailCount: number;
  trailSampleAccum: number;
  trailOpacity: number;
  launchDistOrigin: THREE.Vector3;
}

interface ParticleEntity {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  maxLife: number;
  size: number;
  color: THREE.Color;
}

interface PennantEntity {
  pivot: THREE.Group;
  geometry: THREE.PlaneGeometry;
  basePositions: Float32Array;
  phaseOffset: number;
  currentYaw: number;
}

const STORAGE_BEST_KEY = 'valdor_archery_best_v1';

const GRAVITY = 9.81;
const AIR_DRAG = 0.042;
const WIND_ACCEL_FACTOR = 0.56;
const MIN_ARROW_SPEED = 20;
const MAX_ARROW_SPEED = 59;
const MIN_RELEASE_POWER = 0.14;
const DRAW_DURATION_SEC = 0.96;
const FIXED_PHYSICS_DT = 1 / 180;
const TRAIL_MAX_POINTS = 34;
const PREVIEW_DOT_COUNT = 26;
const MAX_PARTICLES = 96;
const WIND_MOTE_COUNT = 88;

const YAW_LIMIT = 0.48;
const PITCH_MIN = -0.11;
const PITCH_MAX = 0.42;

const SHOOTER_EYE = new THREE.Vector3(0, 1.72, 0.4);
const TARGET_FACE_LOCAL_Z = 0.148;

// Reusable module-scope math objects (zero per-frame GC allocation)
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _v4 = new THREE.Vector3();
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _worldUp = new THREE.Vector3(0, 1, 0);
const _arrowDirRef = new THREE.Vector3(0, 0, -1);
const _q1 = new THREE.Quaternion();
const _q2 = new THREE.Quaternion();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _mat4 = new THREE.Matrix4();
const _mat4Inv = new THREE.Matrix4();
const _scale = new THREE.Vector3();
const _color = new THREE.Color();
const _simPos = new THREE.Vector3();
const _simVel = new THREE.Vector3();
const _windVec = new THREE.Vector3();

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function loadBestScore(): number {
  try {
    const raw = window.localStorage.getItem(STORAGE_BEST_KEY);
    if (!raw) return 0;
    const parsed = Number.parseInt(raw, 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
  } catch {
    return 0;
  }
}

function saveBestScore(value: number): void {
  try {
    window.localStorage.setItem(STORAGE_BEST_KEY, String(Math.floor(value)));
  } catch {
    // Ignore storage quota or sandbox restrictions
  }
}

function groundHeightAt(x: number, z: number): number {
  // Keep playable fairway flat and crisp for grounded tripods & rail tracks
  const laneHalfWidth = 13.8;
  const sideDist = Math.max(0, Math.abs(x) - laneHalfWidth);
  // Gentle rolling valley meadow embankments that frame the range without hiding the alpine peaks
  const sideRise = sideDist > 0 ? Math.min(13.5, Math.pow(sideDist, 1.15) * 0.19) : 0;

  // Realistic low earthen safety berm right behind z = -72, peaking at ~3.8 m so the sky & peaks shine
  const bermDist = z + 81;
  const backBerm = Math.exp(-(bermDist * bermDist) / 140) * 3.8;

  // Mild natural crest far behind the shooting deck
  const rearDist = Math.max(0, z - 8);
  const rearRise = rearDist > 0 ? Math.min(8, Math.pow(rearDist, 1.1) * 0.16) : 0;

  const edgeMask = THREE.MathUtils.clamp((sideDist + Math.max(0, -72 - z) + rearDist) / 16, 0, 1);
  const undulation =
    (Math.sin(x * 0.055 + 0.7) * Math.cos(z * 0.048 - 0.3) * 1.15 +
      Math.sin(x * 0.12 - z * 0.085) * 0.36) *
    edgeMask;

  return Math.max(0, sideRise + backBerm + rearRise + undulation);
}

function getRoundConfig(round: number): RoundConfig {
  const presets: RoundConfig[] = [
    {
      round: 1,
      title: 'Clairière calme',
      arrows: 6,
      windMin: 0.5,
      windMax: 1.3,
      headwindFactor: 0.15,
      gustStrength: 0.22,
      previewSeconds: 0.64,
      targets: [
        { x: 0, z: 18, baseY: 1.55, radius: 0.96, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: -3.8, z: 24, baseY: 1.62, radius: 0.92, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 4.1, z: 29, baseY: 1.7, radius: 0.9, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
      ],
    },
    {
      round: 2,
      title: 'Brise matinale',
      arrows: 6,
      windMin: 1.9,
      windMax: 3.3,
      headwindFactor: 0.28,
      gustStrength: 0.45,
      previewSeconds: 0.5,
      targets: [
        { x: -4.4, z: 24, baseY: 1.55, radius: 0.86, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 0.8, z: 33, baseY: 1.82, radius: 0.84, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 5.0, z: 40, baseY: 1.68, radius: 0.84, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
      ],
    },
    {
      round: 3,
      title: 'Cibles en mouvement',
      arrows: 7,
      windMin: 2.5,
      windMax: 4.2,
      headwindFactor: 0.35,
      gustStrength: 0.6,
      previewSeconds: 0.42,
      targets: [
        { x: -5.2, z: 25, baseY: 1.6, radius: 0.82, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 0.4, z: 31, baseY: 1.65, radius: 0.82, motion: 'horizontal', amplitude: 3.0, speed: 0.78, phase: 0.4 },
        { x: 5.6, z: 38, baseY: 1.88, radius: 0.8, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: -1.2, z: 44, baseY: 1.72, radius: 0.8, motion: 'horizontal', amplitude: 3.4, speed: 0.66, phase: 2.2 },
      ],
    },
    {
      round: 4,
      title: 'Longue portée',
      arrows: 7,
      windMin: 3.6,
      windMax: 5.5,
      headwindFactor: 0.45,
      gustStrength: 0.8,
      previewSeconds: 0.36,
      targets: [
        { x: -5.6, z: 33, baseY: 1.62, radius: 0.76, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 2.4, z: 41, baseY: 1.75, radius: 0.76, motion: 'horizontal', amplitude: 3.5, speed: 0.88, phase: 1.1 },
        { x: -3.2, z: 49, baseY: 2.05, radius: 0.78, motion: 'vertical', amplitude: 0.75, speed: 0.95, phase: 0.2 },
        { x: 4.6, z: 56, baseY: 1.78, radius: 0.78, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
      ],
    },
    {
      round: 5,
      title: 'Rafales alpines',
      arrows: 8,
      windMin: 4.8,
      windMax: 7.0,
      headwindFactor: 0.55,
      gustStrength: 1.05,
      previewSeconds: 0.31,
      targets: [
        { x: -6.0, z: 31, baseY: 1.65, radius: 0.73, motion: 'horizontal', amplitude: 2.6, speed: 1.02, phase: 0.3 },
        { x: 5.4, z: 38, baseY: 2.05, radius: 0.73, motion: 'vertical', amplitude: 0.82, speed: 1.08, phase: 1.7 },
        { x: -0.6, z: 46, baseY: 1.72, radius: 0.73, motion: 'horizontal', amplitude: 3.8, speed: 0.92, phase: 2.9 },
        { x: -5.2, z: 54, baseY: 1.9, radius: 0.75, motion: 'static', amplitude: 0, speed: 0, phase: 0 },
        { x: 3.4, z: 60, baseY: 1.82, radius: 0.76, motion: 'horizontal', amplitude: 3.2, speed: 0.76, phase: 4.1 },
      ],
    },
  ];

  if (round <= presets.length) {
    return presets[round - 1];
  }

  // Deterministic escalating rounds for stage 6+
  const extra = round - presets.length;
  const rand = seededRandom(round * 7919 + 313);
  const count = Math.min(6, 5 + Math.floor(extra / 2));
  const targets: TargetBlueprint[] = [];
  const laneSpan = 12.2;
  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0.5 : i / (count - 1);
    const z = Math.round(33 + t * Math.min(31, 24 + extra * 1.5) + (rand() - 0.5) * 2.5);
    const motionRoll = rand();
    const motion: TargetMotion =
      motionRoll < 0.56 ? 'horizontal' : motionRoll < 0.82 ? 'vertical' : 'static';
    const amplitude =
      motion === 'horizontal'
        ? 2.7 + rand() * 1.5
        : motion === 'vertical'
          ? 0.68 + rand() * 0.32
          : 0;
    const rawX = (rand() * 2 - 1) * (laneSpan * 0.5 - (motion === 'horizontal' ? amplitude * 0.55 : 0));
    const speed =
      motion === 'static' ? 0 : Math.min(1.5, 0.82 + extra * 0.08 + rand() * 0.28);
    targets.push({
      x: Number(rawX.toFixed(2)),
      z,
      baseY: motion === 'vertical' ? 2.18 : 1.58 + rand() * 0.42,
      radius: Math.max(0.64, 0.73 - extra * 0.016),
      motion,
      amplitude,
      speed,
      phase: rand() * Math.PI * 2,
    });
  }

  return {
    round,
    title: extra % 2 === 1 ? 'Col des vents' : 'Maîtrise du vallon',
    arrows: count + 3,
    windMin: Math.min(8.2, 5.2 + extra * 0.55),
    windMax: Math.min(10.8, 7.4 + extra * 0.65),
    headwindFactor: 0.6,
    gustStrength: Math.min(1.8, 1.15 + extra * 0.14),
    previewSeconds: Math.max(0.24, 0.3 - extra * 0.014),
    targets,
  };
}

function describeWindDirection(wx: number, wz: number): string {
  const speed = Math.hypot(wx, wz);
  if (speed < 0.45) return 'Calme';
  const absX = Math.abs(wx);
  const absZ = Math.abs(wz);
  const horiz = wx > 0 ? 'droite' : 'gauche';
  const depth = wz > 0 ? 'face' : 'dos';
  if (absX > absZ * 2.1) return `Vers la ${horiz}`;
  if (absZ > absX * 2.1) return wz > 0 ? 'Vent de face' : 'Vent de dos';
  return `${wx > 0 ? 'Droite' : 'Gauche'} · ${depth}`;
}

function evaluateRingScore(normalizedDist: number): {
  label: string;
  basePoints: number;
  tone: 'gold' | 'hit' | 'muted';
} {
  if (normalizedDist <= 0.11) return { label: 'Mouche', basePoints: 100, tone: 'gold' };
  if (normalizedDist <= 0.23) return { label: 'Or', basePoints: 90, tone: 'gold' };
  if (normalizedDist <= 0.37) return { label: 'Rouge', basePoints: 80, tone: 'hit' };
  if (normalizedDist <= 0.51) return { label: 'Rouge', basePoints: 70, tone: 'hit' };
  if (normalizedDist <= 0.64) return { label: 'Bleu', basePoints: 60, tone: 'hit' };
  if (normalizedDist <= 0.76) return { label: 'Bleu', basePoints: 50, tone: 'hit' };
  if (normalizedDist <= 0.89) return { label: 'Noir', basePoints: 30, tone: 'muted' };
  return { label: 'Blanc', basePoints: 15, tone: 'muted' };
}

function stepBallistics(
  pos: THREE.Vector3,
  vel: THREE.Vector3,
  wind: THREE.Vector3,
  dt: number,
): void {
  const ax = wind.x * WIND_ACCEL_FACTOR - vel.x * AIR_DRAG;
  const ay = -GRAVITY - vel.y * AIR_DRAG;
  const az = wind.z * WIND_ACCEL_FACTOR - vel.z * AIR_DRAG;
  vel.x += ax * dt;
  vel.y += ay * dt;
  vel.z += az * dt;
  pos.x += vel.x * dt;
  pos.y += vel.y * dt;
  pos.z += vel.z * dt;
}

// ============================================================================
// 2. PROCEDURAL CANVAS TEXTURES (ZERO EXTERNAL ASSETS / ZERO 404s)
// ============================================================================

interface TextureBundle {
  targetFace: THREE.CanvasTexture;
  straw: THREE.CanvasTexture;
  fairway: THREE.CanvasTexture;
  terrain: THREE.CanvasTexture;
  wood: THREE.CanvasTexture;
  woodDark: THREE.CanvasTexture;
  sky: THREE.CanvasTexture;
  contactShadow: THREE.CanvasTexture;
  linen: THREE.CanvasTexture;
  distanceMaps: Map<number, THREE.CanvasTexture>;
  dispose: () => void;
}

function createProceduralTextures(maxAnisotropy: number): TextureBundle {
  const created: THREE.CanvasTexture[] = [];
  const register = (canvas: HTMLCanvasElement, srgb = true, aniso = maxAnisotropy) => {
    const tex = new THREE.CanvasTexture(canvas);
    if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = aniso;
    tex.needsUpdate = true;
    created.push(tex);
    return tex;
  };

  // 1. High-resolution FITA-inspired concentric archery target face
  const faceCanvas = document.createElement('canvas');
  faceCanvas.width = 1024;
  faceCanvas.height = 1024;
  const fCtx = faceCanvas.getContext('2d')!;
  const cx = 512;
  const cy = 512;
  const maxR = 496;

  fCtx.fillStyle = '#ede6d3';
  fCtx.fillRect(0, 0, 1024, 1024);

  const bands: Array<{ r: number; fill: string; stroke: string }> = [
    { r: 1.0, fill: '#f3efe4', stroke: '#4d483e' },
    { r: 0.89, fill: '#26292d', stroke: '#4f555c' },
    { r: 0.76, fill: '#2f6f99', stroke: '#1d4560' },
    { r: 0.64, fill: '#377eae', stroke: '#1d4560' },
    { r: 0.51, fill: '#be3a30', stroke: '#7a221c' },
    { r: 0.37, fill: '#cf4237', stroke: '#7a221c' },
    { r: 0.23, fill: '#e5b339', stroke: '#936e18' },
    { r: 0.11, fill: '#f1c754', stroke: '#8c6614' },
  ];

  for (const band of bands) {
    fCtx.beginPath();
    fCtx.arc(cx, cy, maxR * band.r, 0, Math.PI * 2);
    fCtx.fillStyle = band.fill;
    fCtx.fill();
    fCtx.lineWidth = band.r === 0.11 ? 3 : 2.2;
    fCtx.strokeStyle = band.stroke;
    fCtx.stroke();
  }

  // Subtle woven inner X center mark
  fCtx.strokeStyle = 'rgba(72, 48, 8, 0.78)';
  fCtx.lineWidth = 3;
  fCtx.beginPath();
  fCtx.moveTo(cx - 11, cy);
  fCtx.lineTo(cx + 11, cy);
  fCtx.moveTo(cx, cy - 11);
  fCtx.lineTo(cx, cy + 11);
  fCtx.stroke();

  // Subtle matte paper fiber texture overlay
  const faceRand = seededRandom(42);
  fCtx.fillStyle = 'rgba(40, 32, 20, 0.028)';
  for (let i = 0; i < 2600; i++) {
    const px = faceRand() * 1024;
    const py = faceRand() * 1024;
    fCtx.fillRect(px, py, 2 + faceRand() * 5, 1.5);
  }
  // Fine radial outer vignette where paper folds over straw butt
  const edgeGrad = fCtx.createRadialGradient(cx, cy, maxR * 0.88, cx, cy, maxR * 1.02);
  edgeGrad.addColorStop(0, 'rgba(0,0,0,0)');
  edgeGrad.addColorStop(1, 'rgba(32,24,14,0.22)');
  fCtx.fillStyle = edgeGrad;
  fCtx.fillRect(0, 0, 1024, 1024);

  const targetFace = register(faceCanvas, true);

  // 2. Woven coiled golden straw butt side texture
  const strawCanvas = document.createElement('canvas');
  strawCanvas.width = 512;
  strawCanvas.height = 256;
  const sCtx = strawCanvas.getContext('2d')!;
  sCtx.fillStyle = '#b9934c';
  sCtx.fillRect(0, 0, 512, 256);
  const sRand = seededRandom(107);
  for (let i = 0; i < 1400; i++) {
    const y = sRand() * 256;
    const x = sRand() * 512;
    const w = 18 + sRand() * 48;
    const shade = Math.floor(sRand() * 42) - 20;
    sCtx.fillStyle = `rgb(${188 + shade}, ${151 + Math.floor(shade * 0.85)}, ${78 + Math.floor(shade * 0.55)})`;
    sCtx.fillRect(x, y, w, 2 + sRand() * 2.5);
  }
  // Subtle coiled binder twine ribs
  sCtx.strokeStyle = 'rgba(84, 60, 26, 0.55)';
  sCtx.lineWidth = 3;
  for (let y = 26; y < 256; y += 36) {
    sCtx.beginPath();
    sCtx.moveTo(0, y);
    sCtx.lineTo(512, y);
    sCtx.stroke();
  }
  const straw = register(strawCanvas, true, Math.min(8, maxAnisotropy));
  straw.wrapS = THREE.RepeatWrapping;
  straw.wrapT = THREE.RepeatWrapping;
  straw.repeat.set(4, 1);

  // 3. Mown grass fairway texture (alternating bands aid depth perception!)
  const fairCanvas = document.createElement('canvas');
  fairCanvas.width = 512;
  fairCanvas.height = 512;
  const gCtx = fairCanvas.getContext('2d')!;
  gCtx.fillStyle = '#3f6234';
  gCtx.fillRect(0, 0, 512, 256);
  gCtx.fillStyle = '#4a713c';
  gCtx.fillRect(0, 256, 512, 256);
  const gRand = seededRandom(204);
  for (let i = 0; i < 9000; i++) {
    const px = gRand() * 512;
    const py = gRand() * 512;
    const bright = gRand() > 0.5;
    gCtx.fillStyle = bright ? 'rgba(148, 178, 102, 0.16)' : 'rgba(42, 66, 34, 0.17)';
    gCtx.fillRect(px, py, 1.5, 4 + gRand() * 7);
  }
  // Subtle fine chalk cross-line separating mowing pass
  gCtx.fillStyle = 'rgba(242, 238, 224, 0.08)';
  gCtx.fillRect(0, 0, 512, 3);
  gCtx.fillRect(0, 256, 512, 3);

  const fairway = register(fairCanvas, true);
  fairway.wrapS = THREE.RepeatWrapping;
  fairway.wrapT = THREE.RepeatWrapping;
  fairway.repeat.set(4, 7.6);

  // 4. Surrounding organic alpine meadow texture
  const terCanvas = document.createElement('canvas');
  terCanvas.width = 512;
  terCanvas.height = 512;
  const tCtx = terCanvas.getContext('2d')!;
  tCtx.fillStyle = '#c8cfc0';
  tCtx.fillRect(0, 0, 512, 512);
  const tRand = seededRandom(888);
  for (let i = 0; i < 6500; i++) {
    const x = tRand() * 512;
    const y = tRand() * 512;
    const r = 1.5 + tRand() * 6;
    tCtx.fillStyle =
      tRand() > 0.45 ? 'rgba(255, 252, 240, 0.08)' : 'rgba(48, 60, 42, 0.09)';
    tCtx.beginPath();
    tCtx.arc(x, y, r, 0, Math.PI * 2);
    tCtx.fill();
  }
  const terrain = register(terCanvas, true, Math.min(8, maxAnisotropy));
  terrain.wrapS = THREE.RepeatWrapping;
  terrain.wrapT = THREE.RepeatWrapping;
  terrain.repeat.set(22, 22);

  // 5. Warm oak wood texture + dark walnut variant
  const makeWood = (base: [number, number, number], seed: number) => {
    const wc = document.createElement('canvas');
    wc.width = 256;
    wc.height = 512;
    const ctx = wc.getContext('2d')!;
    ctx.fillStyle = `rgb(${base[0]},${base[1]},${base[2]})`;
    ctx.fillRect(0, 0, 256, 512);
    const wr = seededRandom(seed);
    for (let i = 0; i < 240; i++) {
      const x = wr() * 256;
      const d = Math.floor((wr() - 0.5) * 32);
      ctx.strokeStyle = `rgba(${Math.max(0, base[0] + d)},${Math.max(0, base[1] + d)},${Math.max(0, base[2] + d)},0.48)`;
      ctx.lineWidth = 1 + wr() * 3;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.bezierCurveTo(
        x + (wr() - 0.5) * 14,
        170,
        x + (wr() - 0.5) * 14,
        340,
        x + (wr() - 0.5) * 6,
        512,
      );
      ctx.stroke();
    }
    const tex = register(wc, true, Math.min(8, maxAnisotropy));
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    return tex;
  };
  const wood = makeWood([138, 102, 66], 303);
  const woodDark = makeWood([74, 50, 34], 409);

  // 6. Sunlit alpine sky dome canvas texture
  const skyCanvas = document.createElement('canvas');
  skyCanvas.width = 1024;
  skyCanvas.height = 512;
  const skCtx = skyCanvas.getContext('2d')!;
  const grad = skCtx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, '#4476b0');
  grad.addColorStop(0.24, '#6a9ccc');
  grad.addColorStop(0.43, '#b5d0e1');
  grad.addColorStop(0.51, '#dfe8e7');
  grad.addColorStop(0.58, '#d4ddd4');
  grad.addColorStop(1.0, '#62745f');
  skCtx.fillStyle = grad;
  skCtx.fillRect(0, 0, 1024, 512);

  // Soft golden sun glow matching key light azimuth
  const sunX = 330;
  const sunY = 178;
  const sunGlow = skCtx.createRadialGradient(sunX, sunY, 6, sunX, sunY, 195);
  sunGlow.addColorStop(0, 'rgba(255, 250, 232, 0.92)');
  sunGlow.addColorStop(0.14, 'rgba(255, 238, 196, 0.44)');
  sunGlow.addColorStop(0.48, 'rgba(255, 224, 174, 0.14)');
  sunGlow.addColorStop(1, 'rgba(255, 224, 174, 0)');
  skCtx.fillStyle = sunGlow;
  skCtx.fillRect(0, 0, 1024, 512);

  // Soft painterly wispy cirrus clouds
  const cRand = seededRandom(519);
  for (let i = 0; i < 42; i++) {
    const x = cRand() * 1024;
    const y = 78 + cRand() * 145;
    const rx = 46 + cRand() * 115;
    const ry = 7 + cRand() * 18;
    const cg = skCtx.createRadialGradient(x, y, 2, x, y, rx);
    cg.addColorStop(0, 'rgba(255, 252, 245, 0.25)');
    cg.addColorStop(0.55, 'rgba(248, 250, 252, 0.10)');
    cg.addColorStop(1, 'rgba(248, 250, 252, 0)');
    skCtx.save();
    skCtx.translate(x, y);
    skCtx.scale(1, ry / rx);
    skCtx.fillStyle = cg;
    skCtx.beginPath();
    skCtx.arc(0, 0, rx, 0, Math.PI * 2);
    skCtx.fill();
    skCtx.restore();
  }
  const sky = register(skyCanvas, true, 1);

  // 7. Radial soft contact shadow plane texture
  const shCanvas = document.createElement('canvas');
  shCanvas.width = 256;
  shCanvas.height = 256;
  const shCtx = shCanvas.getContext('2d')!;
  const shGrad = shCtx.createRadialGradient(128, 128, 10, 128, 128, 124);
  shGrad.addColorStop(0, 'rgba(18, 26, 16, 0.56)');
  shGrad.addColorStop(0.55, 'rgba(18, 26, 16, 0.24)');
  shGrad.addColorStop(1, 'rgba(18, 26, 16, 0)');
  shCtx.fillStyle = shGrad;
  shCtx.fillRect(0, 0, 256, 256);
  const contactShadow = register(shCanvas, false, 1);

  // 8. Woven linen pennant stripe texture
  const linCanvas = document.createElement('canvas');
  linCanvas.width = 256;
  linCanvas.height = 64;
  const lCtx = linCanvas.getContext('2d')!;
  lCtx.fillStyle = '#c43e31';
  lCtx.fillRect(0, 0, 256, 64);
  lCtx.fillStyle = '#f2ead7';
  lCtx.fillRect(36, 0, 24, 64);
  lCtx.fillRect(102, 0, 14, 64);
  const linen = register(linCanvas, true, Math.min(8, maxAnisotropy));

  // 9. Crisp range distance marker plaques
  const distanceMaps = new Map<number, THREE.CanvasTexture>();
  for (const dist of [15, 25, 35, 45, 60]) {
    const dc = document.createElement('canvas');
    dc.width = 256;
    dc.height = 128;
    const dCtx = dc.getContext('2d')!;
    dCtx.fillStyle = '#263029';
    dCtx.fillRect(0, 0, 256, 128);
    dCtx.strokeStyle = 'rgba(216, 178, 92, 0.72)';
    dCtx.lineWidth = 6;
    dCtx.strokeRect(8, 8, 240, 112);
    dCtx.fillStyle = '#f5f1e6';
    dCtx.font = '600 56px "JetBrains Mono", monospace';
    dCtx.textAlign = 'center';
    dCtx.textBaseline = 'middle';
    dCtx.fillText(`${dist} m`, 128, 66);
    distanceMaps.set(dist, register(dc, true));
  }

  return {
    targetFace,
    straw,
    fairway,
    terrain,
    wood,
    woodDark,
    sky,
    contactShadow,
    linen,
    distanceMaps,
    dispose: () => {
      for (const tex of created) tex.dispose();
    },
  };
}

// ============================================================================
// 3. PROCEDURAL WEB AUDIO SYNTHESIZER
// ============================================================================

class ArcheryAudio {
  private ctx: AudioContext | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;
  private lastCreakTime = 0;

  setMuted(value: boolean): void {
    this.muted = value;
  }

  private ensureContext(): AudioContext | null {
    if (this.muted) return null;
    if (!this.ctx) {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtor) return null;
      try {
        this.ctx = new AudioCtor();
      } catch {
        return null;
      }
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => undefined);
    }
    if (!this.noiseBuffer && this.ctx) {
      const sampleRate = this.ctx.sampleRate;
      const length = Math.floor(sampleRate * 0.6);
      const buffer = this.ctx.createBuffer(1, length, sampleRate);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < length; i++) {
        data[i] = Math.random() * 2 - 1;
      }
      this.noiseBuffer = buffer;
    }
    return this.ctx;
  }

  unlock(): void {
    this.ensureContext();
  }

  playDrawTick(power: number): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuffer) return;
    const now = ctx.currentTime;
    if (now - this.lastCreakTime < 0.085) return;
    this.lastCreakTime = now;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(260 + power * 280, now);
    filter.Q.setValueAtTime(6.5, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.025 + power * 0.015, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.075);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    src.start(now);
    src.stop(now + 0.08);
  }

  playRelease(power: number): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuffer) return;
    const now = ctx.currentTime;

    // Braided string percussive twang
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'triangle';
    const baseFreq = 115 + power * 68;
    osc.frequency.setValueAtTime(baseFreq * 1.45, now);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.72, now + 0.14);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.54, now + 0.34);

    oscGain.gain.setValueAtTime(0.0001, now);
    oscGain.gain.linearRampToValueAtTime(0.16 + power * 0.09, now + 0.006);
    oscGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.34);
    osc.connect(oscGain);
    oscGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.36);

    // Feathered arrow air whoosh
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1750 + power * 950, now);
    bp.frequency.exponentialRampToValueAtTime(520, now + 0.22);
    bp.Q.setValueAtTime(2.0, now);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.0001, now);
    nGain.gain.linearRampToValueAtTime(0.08 + power * 0.07, now + 0.025);
    nGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
    noise.connect(bp);
    bp.connect(nGain);
    nGain.connect(ctx.destination);
    noise.start(now);
    noise.stop(now + 0.26);
  }

  playTargetHit(isGold: boolean): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuffer) return;
    const now = ctx.currentTime;

    // Dense coiled straw thwack
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(165, now);
    osc.frequency.exponentialRampToValueAtTime(52, now + 0.11);
    g.gain.setValueAtTime(0.28, now);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.13);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.15);

    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(1150, now);
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.16, now);
    ng.gain.exponentialRampToValueAtTime(0.0001, now + 0.085);
    noise.connect(lp);
    lp.connect(ng);
    ng.connect(ctx.destination);
    noise.start(now);
    noise.stop(now + 0.095);

    // Subtle warm harmonic bell accent for Gold / Bullseye
    if (isGold) {
      const notes = [587.33, 880];
      notes.forEach((freq, idx) => {
        const bell = ctx.createOscillator();
        const bg = ctx.createGain();
        bell.type = 'sine';
        const start = now + idx * 0.055;
        bell.frequency.setValueAtTime(freq, start);
        bg.gain.setValueAtTime(0.0001, start);
        bg.gain.linearRampToValueAtTime(0.095, start + 0.012);
        bg.gain.exponentialRampToValueAtTime(0.0001, start + 0.58);
        bell.connect(bg);
        bg.connect(ctx.destination);
        bell.start(start);
        bell.stop(start + 0.62);
      });
    }
  }

  playTurfHit(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(92, now);
    osc.frequency.exponentialRampToValueAtTime(36, now + 0.09);
    g.gain.setValueAtTime(0.14, now);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.1);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.12);
  }

  playRoundClear(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    [392.0, 493.88, 587.33, 783.99].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      const t = now + idx * 0.09;
      osc.frequency.setValueAtTime(freq, t);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.085, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.65);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.68);
    });
  }

  playGameOver(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    [329.63, 293.66, 246.94].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      const t = now + idx * 0.14;
      osc.frequency.setValueAtTime(freq, t);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(0.075, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.55);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.58);
    });
  }

  dispose(): void {
    if (this.ctx) {
      void this.ctx.close().catch(() => undefined);
      this.ctx = null;
    }
  }
}

// ============================================================================
// 4. COMPOSITE 3D PROCEDURAL MODEL BUILDERS
// ============================================================================

interface SharedMaterials {
  walnut: THREE.MeshPhysicalMaterial;
  limbMaple: THREE.MeshPhysicalMaterial;
  leather: THREE.MeshStandardMaterial;
  horn: THREE.MeshStandardMaterial;
  brass: THREE.MeshStandardMaterial;
  steel: THREE.MeshStandardMaterial;
  fiberAmber: THREE.MeshBasicMaterial;
  oak: THREE.MeshStandardMaterial;
  oakDark: THREE.MeshStandardMaterial;
  iron: THREE.MeshStandardMaterial;
  stone: THREE.MeshStandardMaterial;
  strawMat: THREE.MeshStandardMaterial;
  targetFaceMat: THREE.MeshStandardMaterial;
  contactMat: THREE.MeshBasicMaterial;
  arrowShaft: THREE.MeshStandardMaterial;
  fletchIvory: THREE.MeshStandardMaterial;
  fletchRed: THREE.MeshStandardMaterial;
  crestGold: THREE.MeshStandardMaterial;
  nockRed: THREE.MeshStandardMaterial;
  linenMat: THREE.MeshStandardMaterial;
  dispose: () => void;
}

function createSharedMaterials(tex: TextureBundle): SharedMaterials {
  const list: THREE.Material[] = [];
  const keep = <T extends THREE.Material>(m: T): T => {
    list.push(m);
    return m;
  };

  return {
    walnut: keep(
      new THREE.MeshPhysicalMaterial({
        map: tex.woodDark,
        color: 0x6b472d,
        roughness: 0.42,
        metalness: 0.04,
        clearcoat: 0.35,
        clearcoatRoughness: 0.32,
        envMapIntensity: 0.7,
      }),
    ),
    limbMaple: keep(
      new THREE.MeshPhysicalMaterial({
        color: 0xd4c3a3,
        roughness: 0.38,
        metalness: 0.02,
        clearcoat: 0.55,
        clearcoatRoughness: 0.26,
        envMapIntensity: 0.72,
      }),
    ),
    leather: keep(
      new THREE.MeshStandardMaterial({
        color: 0x3b2619,
        roughness: 0.92,
        metalness: 0.0,
        envMapIntensity: 0.35,
      }),
    ),
    horn: keep(
      new THREE.MeshStandardMaterial({
        color: 0x1e1d1c,
        roughness: 0.34,
        metalness: 0.12,
        envMapIntensity: 0.9,
      }),
    ),
    brass: keep(
      new THREE.MeshStandardMaterial({
        color: 0xd9b052,
        roughness: 0.26,
        metalness: 0.88,
        envMapIntensity: 1.05,
      }),
    ),
    steel: keep(
      new THREE.MeshStandardMaterial({
        color: 0xc9d0d6,
        roughness: 0.22,
        metalness: 0.92,
        envMapIntensity: 1.1,
      }),
    ),
    fiberAmber: keep(new THREE.MeshBasicMaterial({ color: 0xffc845 })),
    oak: keep(
      new THREE.MeshStandardMaterial({
        map: tex.wood,
        color: 0xc8a47b,
        roughness: 0.84,
        metalness: 0.02,
        envMapIntensity: 0.45,
      }),
    ),
    oakDark: keep(
      new THREE.MeshStandardMaterial({
        map: tex.woodDark,
        color: 0x8d6e4f,
        roughness: 0.88,
        metalness: 0.02,
        envMapIntensity: 0.42,
      }),
    ),
    iron: keep(
      new THREE.MeshStandardMaterial({
        color: 0x394045,
        roughness: 0.46,
        metalness: 0.78,
        envMapIntensity: 0.85,
      }),
    ),
    stone: keep(
      new THREE.MeshStandardMaterial({
        color: 0x8f948e,
        roughness: 0.92,
        metalness: 0.02,
        envMapIntensity: 0.38,
      }),
    ),
    strawMat: keep(
      new THREE.MeshStandardMaterial({
        map: tex.straw,
        color: 0xe3c888,
        roughness: 0.94,
        metalness: 0.0,
        envMapIntensity: 0.32,
      }),
    ),
    targetFaceMat: keep(
      new THREE.MeshStandardMaterial({
        map: tex.targetFace,
        roughness: 0.86,
        metalness: 0.0,
        envMapIntensity: 0.28,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
      }),
    ),
    contactMat: keep(
      new THREE.MeshBasicMaterial({
        map: tex.contactShadow,
        transparent: true,
        depthWrite: false,
        opacity: 0.56,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
    ),
    arrowShaft: keep(
      new THREE.MeshStandardMaterial({
        color: 0xc79c63,
        roughness: 0.52,
        metalness: 0.04,
        envMapIntensity: 0.55,
      }),
    ),
    fletchIvory: keep(
      new THREE.MeshStandardMaterial({
        color: 0xf4efe2,
        roughness: 0.86,
        metalness: 0.0,
        side: THREE.DoubleSide,
      }),
    ),
    fletchRed: keep(
      new THREE.MeshStandardMaterial({
        color: 0xc83e31,
        roughness: 0.82,
        metalness: 0.0,
        side: THREE.DoubleSide,
      }),
    ),
    crestGold: keep(
      new THREE.MeshStandardMaterial({
        color: 0xdcb34e,
        roughness: 0.34,
        metalness: 0.68,
      }),
    ),
    nockRed: keep(
      new THREE.MeshStandardMaterial({
        color: 0xb83227,
        roughness: 0.38,
        metalness: 0.08,
      }),
    ),
    linenMat: keep(
      new THREE.MeshStandardMaterial({
        map: tex.linen,
        roughness: 0.88,
        metalness: 0.0,
        side: THREE.DoubleSide,
        envMapIntensity: 0.35,
      }),
    ),
    dispose: () => {
      for (const m of list) m.dispose();
    },
  };
}

interface ArrowGeometryPool {
  shaft: THREE.CylinderGeometry;
  ferrule: THREE.CylinderGeometry;
  tip: THREE.LatheGeometry;
  crest: THREE.CylinderGeometry;
  nock: THREE.CylinderGeometry;
  vane: THREE.ShapeGeometry;
  dispose: () => void;
}

function createArrowGeometryPool(): ArrowGeometryPool {
  // Pivot at steel tip (z = 0); shaft extends backward to nock at z = +0.90
  // so embedded arrows project naturally out of straw/turf and wobble around the stuck tip.
  const tipPoints = [
    new THREE.Vector2(0.0002, 0.056),
    new THREE.Vector2(0.0034, 0.036),
    new THREE.Vector2(0.0062, 0.015),
    new THREE.Vector2(0.0064, 0.0),
    new THREE.Vector2(0.0, 0.0),
  ];
  const tip = new THREE.LatheGeometry(tipPoints, 10);
  tip.rotateX(-Math.PI / 2);
  tip.translate(0, 0, 0.056);

  const ferrule = new THREE.CylinderGeometry(0.0058, 0.0064, 0.028, 8);
  ferrule.rotateX(Math.PI / 2);
  ferrule.translate(0, 0, 0.07);

  const shaft = new THREE.CylinderGeometry(0.0056, 0.0052, 0.81, 8);
  shaft.rotateX(Math.PI / 2);
  shaft.translate(0, 0, 0.488);

  const crest = new THREE.CylinderGeometry(0.006, 0.006, 0.044, 8);
  crest.rotateX(Math.PI / 2);
  crest.translate(0, 0, 0.735);

  const nock = new THREE.CylinderGeometry(0.0056, 0.0066, 0.026, 8);
  nock.rotateX(Math.PI / 2);
  nock.translate(0, 0, 0.896);

  // Shield-cut feather vane rising gently toward trailing edge near nock
  const vaneShape = new THREE.Shape();
  vaneShape.moveTo(0, 0.004);
  vaneShape.lineTo(0.01, 0.022);
  vaneShape.quadraticCurveTo(0.055, 0.025, 0.106, 0.005);
  vaneShape.closePath();
  const vane = new THREE.ShapeGeometry(vaneShape, 6);
  vane.rotateY(Math.PI / 2);
  vane.translate(0, 0, 0.876);

  return {
    shaft,
    ferrule,
    tip,
    crest,
    nock,
    vane,
    dispose: () => {
      shaft.dispose();
      ferrule.dispose();
      tip.dispose();
      crest.dispose();
      nock.dispose();
      vane.dispose();
    },
  };
}

function buildArrowMesh(
  geo: ArrowGeometryPool,
  mats: SharedMaterials,
  castShadow = true,
): { group: THREE.Group; shaftGroup: THREE.Group } {
  const group = new THREE.Group();
  const shaftGroup = new THREE.Group();
  group.add(shaftGroup);

  const shaft = new THREE.Mesh(geo.shaft, mats.arrowShaft);
  shaft.castShadow = castShadow;
  shaftGroup.add(shaft);

  const ferrule = new THREE.Mesh(geo.ferrule, mats.brass);
  shaftGroup.add(ferrule);

  const tip = new THREE.Mesh(geo.tip, mats.steel);
  tip.castShadow = castShadow;
  shaftGroup.add(tip);

  const crest = new THREE.Mesh(geo.crest, mats.crestGold);
  shaftGroup.add(crest);

  const nock = new THREE.Mesh(geo.nock, mats.nockRed);
  shaftGroup.add(nock);

  for (let i = 0; i < 3; i++) {
    const angle = (i * Math.PI * 2) / 3 + Math.PI / 6;
    const vane = new THREE.Mesh(geo.vane, i === 0 ? mats.fletchRed : mats.fletchIvory);
    vane.rotation.z = angle;
    shaftGroup.add(vane);
  }

  return { group, shaftGroup };
}

interface BowRig {
  root: THREE.Group;
  upperJoints: THREE.Group[];
  lowerJoints: THREE.Group[];
  upperTip: THREE.Object3D;
  lowerTip: THREE.Object3D;
  stringPositions: Float32Array;
  stringGeo: THREE.BufferGeometry;
  nockedArrow: THREE.Group;
  updatePose: (draw: number, twang: number, hasArrow: boolean) => void;
  dispose: () => void;
}

function createRecurveBowRig(mats: SharedMaterials, arrowGeo: ArrowGeometryPool): BowRig {
  const root = new THREE.Group();
  const localGeos: THREE.BufferGeometry[] = [];
  const track = <T extends THREE.BufferGeometry>(g: T): T => {
    localGeos.push(g);
    return g;
  };

  // Sculpted beveled walnut riser (ExtrudeGeometry)
  const riserShape = new THREE.Shape();
  riserShape.moveTo(-0.018, -0.23);
  riserShape.quadraticCurveTo(-0.032, -0.11, -0.018, -0.04);
  riserShape.quadraticCurveTo(-0.008, 0.0, -0.019, 0.045);
  riserShape.quadraticCurveTo(-0.036, 0.13, -0.018, 0.23);
  riserShape.lineTo(0.017, 0.23);
  riserShape.quadraticCurveTo(0.012, 0.12, 0.018, 0.035);
  riserShape.quadraticCurveTo(0.025, -0.03, 0.013, -0.11);
  riserShape.lineTo(0.017, -0.23);
  riserShape.closePath();

  const riserGeo = track(
    new THREE.ExtrudeGeometry(riserShape, {
      depth: 0.022,
      bevelEnabled: true,
      bevelThickness: 0.005,
      bevelSize: 0.004,
      bevelSegments: 2,
    }),
  );
  riserGeo.center();
  riserGeo.rotateY(Math.PI / 2);
  const riser = new THREE.Mesh(riserGeo, mats.walnut);
  root.add(riser);

  // Leather ergonomic grip wrap
  const gripGeo = track(new THREE.CylinderGeometry(0.019, 0.021, 0.125, 12));
  gripGeo.scale(0.82, 1, 1.18);
  const grip = new THREE.Mesh(gripGeo, mats.leather);
  grip.position.set(0, -0.045, 0.003);
  root.add(grip);

  // Felt arrow rest shelf
  const shelfGeo = track(new THREE.BoxGeometry(0.024, 0.008, 0.036));
  const shelf = new THREE.Mesh(shelfGeo, mats.leather);
  shelf.position.set(-0.019, 0.022, -0.002);
  root.add(shelf);

  // Limb pocket brass bolts
  const pocketGeo = track(new THREE.BoxGeometry(0.034, 0.038, 0.042));
  const boltGeo = track(new THREE.CylinderGeometry(0.007, 0.007, 0.046, 10));
  boltGeo.rotateX(Math.PI / 2);
  for (const sign of [1, -1]) {
    const pocket = new THREE.Mesh(pocketGeo, mats.iron);
    pocket.position.set(0, sign * 0.215, 0.002);
    root.add(pocket);

    const bolt = new THREE.Mesh(boltGeo, mats.brass);
    bolt.position.set(0, sign * 0.215, 0.002);
    root.add(bolt);
  }

  // Forward brass-collared stabilizer counterweight
  const stabCollar = new THREE.Mesh(
    track(new THREE.CylinderGeometry(0.011, 0.012, 0.026, 10)).rotateX(Math.PI / 2),
    mats.brass,
  );
  stabCollar.position.set(0, -0.145, -0.032);
  root.add(stabCollar);

  const stabRod = new THREE.Mesh(
    track(new THREE.CylinderGeometry(0.0065, 0.0058, 0.22, 10)).rotateX(Math.PI / 2),
    mats.iron,
  );
  stabRod.position.set(0, -0.145, -0.15);
  root.add(stabRod);

  const stabTip = new THREE.Mesh(
    track(new THREE.CylinderGeometry(0.012, 0.012, 0.032, 12)).rotateX(Math.PI / 2),
    mats.brass,
  );
  stabTip.position.set(0, -0.145, -0.268);
  root.add(stabTip);

  // Brass sight arm & aperture ring left of riser window
  const sightArm = new THREE.Mesh(track(new THREE.BoxGeometry(0.006, 0.006, 0.095)), mats.iron);
  sightArm.position.set(-0.022, 0.088, -0.048);
  root.add(sightArm);

  const sightCross = new THREE.Mesh(track(new THREE.BoxGeometry(0.034, 0.005, 0.005)), mats.iron);
  sightCross.position.set(-0.038, 0.088, -0.092);
  root.add(sightCross);

  const sightRing = new THREE.Mesh(track(new THREE.TorusGeometry(0.0155, 0.0019, 8, 22)), mats.brass);
  sightRing.position.set(-0.056, 0.088, -0.092);
  root.add(sightRing);

  const sightPin = new THREE.Mesh(track(new THREE.BoxGeometry(0.012, 0.0018, 0.0018)), mats.iron);
  sightPin.position.set(-0.049, 0.088, -0.092);
  root.add(sightPin);

  const sightBead = new THREE.Mesh(track(new THREE.SphereGeometry(0.0024, 8, 8)), mats.fiberAmber);
  sightBead.position.set(-0.056, 0.088, -0.092);
  root.add(sightBead);

  // Articulated 5-segment recurve upper & lower limbs for crisp zero-GC flexing
  const buildLimbChain = (sign: 1 | -1) => {
    const joints: THREE.Group[] = [];
    const segLengths = [0.115, 0.112, 0.106, 0.098, 0.082];
    const segWidths = [0.033, 0.029, 0.024, 0.019, 0.013];
    const segDepths = [0.011, 0.0095, 0.008, 0.0068, 0.0058];
    let parent: THREE.Object3D = root;

    for (let i = 0; i < segLengths.length; i++) {
      const joint = new THREE.Group();
      if (i === 0) {
        joint.position.set(0, sign * 0.228, 0.003);
      } else {
        joint.position.set(0, sign * segLengths[i - 1], 0);
      }
      const len = segLengths[i];
      const segGeo = track(new THREE.BoxGeometry(segWidths[i], len + 0.006, segDepths[i]));
      segGeo.translate(0, sign * (len * 0.5), 0);
      const segMesh = new THREE.Mesh(segGeo, i === segLengths.length - 1 ? mats.horn : mats.limbMaple);
      joint.add(segMesh);
      parent.add(joint);
      parent = joint;
      joints.push(joint);
    }

    const tip = new THREE.Object3D();
    tip.position.set(0, sign * segLengths[segLengths.length - 1], 0.004);
    parent.add(tip);
    return { joints, tip };
  };

  const upper = buildLimbChain(1);
  const lower = buildLimbChain(-1);

  // Braided bowstring rendered as dynamic thin line + subtle cylinder pair feel via 5-pt curve
  const stringPositions = new Float32Array(3 * 3);
  const stringGeo = track(new THREE.BufferGeometry());
  stringGeo.setAttribute('position', new THREE.BufferAttribute(stringPositions, 3));
  const stringMat = new THREE.LineBasicMaterial({ color: 0xf4eee0 });
  const stringLine = new THREE.Line(stringGeo, stringMat);
  stringLine.frustumCulled = false;
  root.add(stringLine);

  // Brass nocking point bead riding with string center
  const nockBead = new THREE.Mesh(track(new THREE.SphereGeometry(0.0034, 8, 8)), mats.brass);
  root.add(nockBead);

  // Nocked foreground arrow
  const nockedBuilt = buildArrowMesh(arrowGeo, mats, false);
  const nockedArrow = nockedBuilt.group;
  root.add(nockedArrow);

  const restAngles = [0.06, 0.14, 0.21, 0.06, -0.22];
  const flexAngles = [0.06, 0.13, 0.17, 0.2, 0.22];

  const tipLocalUpper = new THREE.Vector3();
  const tipLocalLower = new THREE.Vector3();

  const updatePose = (draw: number, twang: number, hasArrow: boolean) => {
    const bend = draw + twang * 0.06;
    for (let i = 0; i < upper.joints.length; i++) {
      const a = restAngles[i] + bend * flexAngles[i];
      upper.joints[i].rotation.x = a;
      lower.joints[i].rotation.x = -a;
    }

    root.updateMatrixWorld(true);
    _mat4Inv.copy(root.matrixWorld).invert();

    upper.tip.getWorldPosition(tipLocalUpper).applyMatrix4(_mat4Inv);
    lower.tip.getWorldPosition(tipLocalLower).applyMatrix4(_mat4Inv);

    const restNockZ = (tipLocalUpper.z + tipLocalLower.z) * 0.5;
    const nockZ = restNockZ + draw * 0.43 + twang * 0.055;
    const nockX = -0.012 * draw + twang * 0.018;
    const nockY = 0.028;

    stringPositions[0] = tipLocalUpper.x;
    stringPositions[1] = tipLocalUpper.y;
    stringPositions[2] = tipLocalUpper.z;
    stringPositions[3] = nockX;
    stringPositions[4] = nockY;
    stringPositions[5] = nockZ;
    stringPositions[6] = tipLocalLower.x;
    stringPositions[7] = tipLocalLower.y;
    stringPositions[8] = tipLocalLower.z;
    (stringGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;

    nockBead.position.set(nockX, nockY, nockZ);

    nockedArrow.visible = hasArrow;
    if (hasArrow) {
      // Align arrow tip (-Z) from the string nocking point directly across the felt arrow shelf
      _v4.set(-0.021 - nockX, 0.031 - nockY, -0.02 - nockZ).normalize();
      nockedArrow.position.set(nockX, nockY, nockZ).addScaledVector(_v4, 0.896);
      nockedArrow.quaternion.setFromUnitVectors(_arrowDirRef, _v4);
    }
  };

  updatePose(0, 0, true);

  return {
    root,
    upperJoints: upper.joints,
    lowerJoints: lower.joints,
    upperTip: upper.tip,
    lowerTip: lower.tip,
    stringPositions,
    stringGeo,
    nockedArrow,
    updatePose,
    dispose: () => {
      for (const g of localGeos) g.dispose();
      stringMat.dispose();
    },
  };
}

function buildTargetEntity(
  id: number,
  bp: TargetBlueprint,
  mats: SharedMaterials,
  disposables: Array<{ dispose: () => void }>,
): TargetEntity {
  const railGroup = new THREE.Group();
  const anchorGroup = new THREE.Group();
  const buttGroup = new THREE.Group();

  const groundY = groundHeightAt(bp.x, -bp.z);
  const r = bp.radius;

  // Grounded motion tracks so moving patterns are physically clear and believable
  if (bp.motion === 'horizontal') {
    const span = bp.amplitude * 2 + r * 1.9;
    for (const rz of [-0.52, 0.62]) {
      const sleeper = new THREE.Mesh(new THREE.BoxGeometry(span, 0.06, 0.14), mats.oakDark);
      sleeper.position.set(bp.x, groundY + 0.03, -bp.z + rz);
      sleeper.receiveShadow = true;
      railGroup.add(sleeper);
      disposables.push(sleeper.geometry);

      const rail = new THREE.Mesh(new THREE.BoxGeometry(span - 0.12, 0.035, 0.045), mats.iron);
      rail.position.set(bp.x, groundY + 0.072, -bp.z + rz);
      railGroup.add(rail);
      disposables.push(rail.geometry);
    }
    const crossCount = Math.max(4, Math.round(span / 1.4));
    for (let i = 0; i <= crossCount; i++) {
      const cx = bp.x - span * 0.47 + (i / crossCount) * span * 0.94;
      const tie = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.04, 1.38), mats.oakDark);
      tie.position.set(cx, groundY + 0.02, -bp.z + 0.05);
      tie.receiveShadow = true;
      railGroup.add(tie);
      disposables.push(tie.geometry);
    }
    for (const endSign of [-1, 1]) {
      const stop = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.22, 1.32), mats.oak);
      stop.position.set(bp.x + endSign * (span * 0.5), groundY + 0.11, -bp.z + 0.05);
      stop.castShadow = true;
      railGroup.add(stop);
      disposables.push(stop.geometry);
    }
  } else if (bp.motion === 'vertical') {
    const postH = bp.baseY + bp.amplitude + r + 0.32;
    const postOffset = r * 1.18 + 0.08;
    const basePlinth = new THREE.Mesh(new THREE.BoxGeometry(postOffset * 2 + 0.48, 0.09, 0.72), mats.oakDark);
    basePlinth.position.set(bp.x, groundY + 0.045, -bp.z);
    basePlinth.receiveShadow = true;
    railGroup.add(basePlinth);
    disposables.push(basePlinth.geometry);

    for (const side of [-1, 1]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.11, postH, 0.11), mats.oak);
      post.position.set(bp.x + side * postOffset, groundY + postH * 0.5, -bp.z - 0.04);
      post.castShadow = true;
      post.receiveShadow = true;
      railGroup.add(post);
      disposables.push(post.geometry);

      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, postH - 0.16, 8), mats.iron);
      rod.position.set(bp.x + side * (postOffset - 0.08), groundY + postH * 0.5, -bp.z);
      railGroup.add(rod);
      disposables.push(rod.geometry);
    }
    const header = new THREE.Mesh(new THREE.BoxGeometry(postOffset * 2 + 0.34, 0.12, 0.18), mats.oakDark);
    header.position.set(bp.x, groundY + postH + 0.04, -bp.z - 0.02);
    header.castShadow = true;
    railGroup.add(header);
    disposables.push(header.geometry);
  }

  // Contact shadow grounding plane
  const shadowGeo = new THREE.PlaneGeometry(r * 3.1, r * 2.5);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowPlane = new THREE.Mesh(shadowGeo, mats.contactMat);
  shadowPlane.position.set(0, 0.032, -0.2);
  anchorGroup.add(shadowPlane);
  disposables.push(shadowGeo);

  // Oak A-frame tripod stand (for static and horizontal rail targets)
  if (bp.motion !== 'vertical') {
    const legRise = bp.baseY + r * 0.78;
    const baseYOffset = bp.motion === 'horizontal' ? 0.08 : 0;

    if (bp.motion === 'horizontal') {
      const sled = new THREE.Mesh(new THREE.BoxGeometry(r * 1.72, 0.075, 1.3), mats.oak);
      sled.position.set(0, baseYOffset + 0.038, 0.05);
      sled.castShadow = true;
      sled.receiveShadow = true;
      anchorGroup.add(sled);
      disposables.push(sled.geometry);
    }

    const frontSpread = r * 0.76;
    const legGeo = new THREE.BoxGeometry(0.082, legRise + 0.18, 0.082);
    disposables.push(legGeo);
    for (const side of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, mats.oak);
      leg.position.set(side * (frontSpread * 0.56), baseYOffset + legRise * 0.48, -0.14);
      leg.rotation.z = side * Math.atan2(frontSpread * 0.48, legRise);
      leg.rotation.x = -0.11;
      leg.castShadow = true;
      leg.receiveShadow = true;
      anchorGroup.add(leg);
    }

    // Rear diagonal bracing leg
    const backLen = Math.hypot(legRise, 1.05);
    const backGeo = new THREE.BoxGeometry(0.078, backLen, 0.078);
    disposables.push(backGeo);
    const backLeg = new THREE.Mesh(backGeo, mats.oakDark);
    backLeg.position.set(0, baseYOffset + legRise * 0.46, -0.68);
    backLeg.rotation.x = Math.atan2(0.92, legRise);
    backLeg.castShadow = true;
    anchorGroup.add(backLeg);

    // Crossbar shelf under straw butt
    const barGeo = new THREE.BoxGeometry(r * 1.46, 0.08, 0.11);
    disposables.push(barGeo);
    const crossBar = new THREE.Mesh(barGeo, mats.oakDark);
    crossBar.position.set(0, bp.baseY - r * 0.72, -0.06);
    crossBar.castShadow = true;
    anchorGroup.add(crossBar);

    // Apex hinge bolt
    const hingeGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.24, 8);
    hingeGeo.rotateZ(Math.PI / 2);
    disposables.push(hingeGeo);
    const hinge = new THREE.Mesh(hingeGeo, mats.iron);
    hinge.position.set(0, baseYOffset + legRise - 0.04, -0.22);
    anchorGroup.add(hinge);
  }

  // Coiled straw circular butt boss
  buttGroup.position.set(0, bp.baseY, 0.02);
  anchorGroup.add(buttGroup);

  const bossGeo = new THREE.CylinderGeometry(r * 1.08, r * 1.08, 0.28, 36);
  bossGeo.rotateX(Math.PI / 2);
  const bossMesh = new THREE.Mesh(bossGeo, mats.strawMat);
  bossMesh.castShadow = true;
  bossMesh.receiveShadow = true;
  buttGroup.add(bossMesh);
  disposables.push(bossGeo);

  // Dark leather perimeter cinch ring
  const strapGeo = new THREE.TorusGeometry(r * 1.078, 0.018, 8, 36);
  const strap = new THREE.Mesh(strapGeo, mats.leather);
  buttGroup.add(strap);
  disposables.push(strapGeo);

  // Crisp concentric target face disc
  const faceGeo = new THREE.CircleGeometry(r, 48);
  const faceMesh = new THREE.Mesh(faceGeo, mats.targetFaceMat);
  faceMesh.position.z = TARGET_FACE_LOCAL_Z;
  faceMesh.receiveShadow = true;
  buttGroup.add(faceMesh);
  disposables.push(faceGeo);

  // Brass corner mounting pins
  const pinGeo = new THREE.SphereGeometry(0.019, 8, 8);
  disposables.push(pinGeo);
  for (let i = 0; i < 4; i++) {
    const a = Math.PI * 0.25 + (i * Math.PI) / 2;
    const pin = new THREE.Mesh(pinGeo, mats.brass);
    pin.position.set(Math.cos(a) * r * 0.94, Math.sin(a) * r * 0.94, TARGET_FACE_LOCAL_Z + 0.008);
    buttGroup.add(pin);
  }

  // Side slider collars when mounted on vertical guide rods
  if (bp.motion === 'vertical') {
    const armGeo = new THREE.BoxGeometry(r * 2.36, 0.09, 0.09);
    disposables.push(armGeo);
    const arm = new THREE.Mesh(armGeo, mats.oakDark);
    arm.position.set(0, 0, -0.02);
    buttGroup.add(arm);
    const collarGeo = new THREE.CylinderGeometry(0.042, 0.042, 0.14, 10);
    disposables.push(collarGeo);
    for (const side of [-1, 1]) {
      const collar = new THREE.Mesh(collarGeo, mats.brass);
      collar.position.set(side * (r * 1.18), 0, -0.02);
      buttGroup.add(collar);
    }
  }

  // Top active-status pennant flip indicator (vermilion = remaining, lowered gold = validated)
  const flagPivot = new THREE.Group();
  flagPivot.position.set(0, r * 1.07, 0);
  buttGroup.add(flagPivot);

  const stemGeo = new THREE.CylinderGeometry(0.012, 0.014, 0.34, 8);
  stemGeo.translate(0, 0.17, 0);
  const stem = new THREE.Mesh(stemGeo, mats.brass);
  flagPivot.add(stem);
  disposables.push(stemGeo);

  const diamondGeo = new THREE.OctahedronGeometry(0.135, 0);
  diamondGeo.scale(1.05, 1.05, 0.24);
  const flagMat = new THREE.MeshStandardMaterial({
    color: 0xd94b38,
    emissive: 0x52170f,
    emissiveIntensity: 0.4,
    roughness: 0.42,
    metalness: 0.15,
  });
  const diamond = new THREE.Mesh(diamondGeo, flagMat);
  diamond.position.y = 0.39;
  diamond.castShadow = true;
  flagPivot.add(diamond);
  disposables.push(diamondGeo, flagMat);

  // Expanding impact pulse halo on target face
  const pulseGeo = new THREE.RingGeometry(0.06, 0.11, 28);
  const ringPulseMat = new THREE.MeshBasicMaterial({
    color: 0xffe082,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const ringPulseMesh = new THREE.Mesh(pulseGeo, ringPulseMat);
  ringPulseMesh.position.z = TARGET_FACE_LOCAL_Z + 0.015;
  buttGroup.add(ringPulseMesh);
  disposables.push(pulseGeo, ringPulseMat);

  anchorGroup.position.set(bp.x, groundY, -bp.z);

  return {
    id,
    blueprint: bp,
    anchorGroup,
    railGroup,
    buttGroup,
    flagPivot,
    flagMat,
    ringPulseMesh,
    ringPulseMat,
    ringPulseAge: 99,
    hit: false,
    hitCount: 0,
    currentX: bp.x,
    currentY: groundY + bp.baseY,
    currentZ: -bp.z + 0.02,
    recoil: 0,
    recoilVel: 0,
  };
}

function buildRangeEnvironment(
  scene: THREE.Scene,
  tex: TextureBundle,
  mats: SharedMaterials,
  arrowGeo: ArrowGeometryPool,
  disposables: Array<{ dispose: () => void }>,
): { pennants: PennantEntity[]; quiverArrows: THREE.Group[] } {
  const track = <T extends { dispose: () => void }>(item: T): T => {
    disposables.push(item);
    return item;
  };

  // Procedural sky dome matching fog seamlessly
  const skyGeo = track(new THREE.SphereGeometry(245, 32, 20));
  const skyMat = track(
    new THREE.MeshBasicMaterial({
      map: tex.sky,
      side: THREE.BackSide,
      fog: false,
      depthWrite: false,
    }),
  );
  scene.add(new THREE.Mesh(skyGeo, skyMat));

  // Sweeping alpine valley terrain with smooth vertex colors
  const terrainGeo = track(new THREE.PlaneGeometry(260, 260, 96, 96));
  terrainGeo.rotateX(-Math.PI / 2);
  const posAttr = terrainGeo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const cLow = new THREE.Color(0x3f6134);
  const cMid = new THREE.Color(0x34522d);
  const cSlope = new THREE.Color(0x4b5c3e);
  const cRock = new THREE.Color(0x636b65);

  for (let i = 0; i < posAttr.count; i++) {
    const vx = posAttr.getX(i);
    const vz = posAttr.getZ(i) - 72;
    const vy = groundHeightAt(vx, vz);
    posAttr.setXYZ(i, vx, vy, vz);

    if (vy < 2.2) {
      _color.copy(cLow).lerp(cMid, vy / 2.2);
    } else if (vy < 9.0) {
      _color.copy(cMid).lerp(cSlope, (vy - 2.2) / 6.8);
    } else {
      _color.copy(cSlope).lerp(cRock, Math.min(1, (vy - 9.0) / 14));
    }
    colors[i * 3] = _color.r;
    colors[i * 3 + 1] = _color.g;
    colors[i * 3 + 2] = _color.b;
  }
  terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();

  const terrainMat = track(
    new THREE.MeshStandardMaterial({
      map: tex.terrain,
      vertexColors: true,
      roughness: 0.96,
      metalness: 0.0,
      envMapIntensity: 0.3,
    }),
  );
  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  // Mown archery fairway strip (offset slightly upward with polygonOffset)
  const fairwayGeo = track(new THREE.PlaneGeometry(21.5, 76));
  fairwayGeo.rotateX(-Math.PI / 2);
  const fairwayMat = track(
    new THREE.MeshStandardMaterial({
      map: tex.fairway,
      roughness: 0.93,
      metalness: 0.0,
      envMapIntensity: 0.32,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }),
  );
  const fairwayMesh = new THREE.Mesh(fairwayGeo, fairwayMat);
  fairwayMesh.position.set(0, 0.02, -35.5);
  fairwayMesh.receiveShadow = true;
  scene.add(fairwayMesh);

  // Layered distant alpine mountain ridges fading softly into atmospheric fog
  const ridgeConfigs = [
    { radius: 132, baseH: 7.5, amp: 13, color: 0x567178, seed: 11, yOffset: -3 },
    { radius: 170, baseH: 15.5, amp: 24, color: 0x6f8c9f, seed: 29, yOffset: -4 },
    { radius: 208, baseH: 23, amp: 32, color: 0x90abbe, seed: 53, yOffset: -5 },
  ];
  for (const rc of ridgeConfigs) {
    const segs = 72;
    const geom = track(new THREE.CylinderGeometry(rc.radius, rc.radius + 16, 1, segs, 1, true));
    const attr = geom.attributes.position as THREE.BufferAttribute;
    const rRand = seededRandom(rc.seed);
    const offsets = Array.from({ length: segs }, () => rRand() * 6.28);
    for (let i = 0; i < attr.count; i++) {
      const y = attr.getY(i);
      const x = attr.getX(i);
      const z = attr.getZ(i);
      const angle = Math.atan2(x, -z);
      const idx = Math.abs(Math.floor(((angle + Math.PI) / (Math.PI * 2)) * segs)) % segs;
      if (y > 0) {
        const ridgeProfile =
          Math.abs(Math.sin(angle * 3.5 + rc.seed)) * rc.amp * 0.65 +
          Math.abs(Math.sin(angle * 8.2 + offsets[idx] * 0.12)) * rc.amp * 0.35 +
          Math.cos(angle * 2.0) * 5;
        attr.setY(i, rc.baseH + Math.max(2, ridgeProfile));
      } else {
        attr.setY(i, rc.yOffset);
      }
    }
    geom.computeVertexNormals();
    const rMat = track(
      new THREE.MeshStandardMaterial({
        color: rc.color,
        roughness: 0.98,
        metalness: 0.0,
        side: THREE.BackSide,
        envMapIntensity: 0.2,
      }),
    );
    const ridgeMesh = new THREE.Mesh(geom, rMat);
    ridgeMesh.position.set(0, 0, -32);
    scene.add(ridgeMesh);
  }

  // Timber shooting terrace platform with stone border & firing line
  const deckGroup = new THREE.Group();
  const stoneCurb = new THREE.Mesh(track(new THREE.BoxGeometry(7.1, 0.16, 3.6)), mats.stone);
  stoneCurb.position.set(0, 0.04, 0.35);
  stoneCurb.receiveShadow = true;
  deckGroup.add(stoneCurb);

  const deckPlanks = new THREE.Mesh(track(new THREE.BoxGeometry(6.6, 0.09, 3.15)), mats.oak);
  deckPlanks.position.set(0, 0.115, 0.35);
  deckPlanks.receiveShadow = true;
  deckGroup.add(deckPlanks);

  const firingLine = new THREE.Mesh(track(new THREE.BoxGeometry(6.4, 0.02, 0.08)), mats.brass);
  firingLine.position.set(0, 0.162, -1.04);
  deckGroup.add(firingLine);

  const bollardGeo = track(new THREE.BoxGeometry(0.18, 0.86, 0.18));
  const capGeo = track(new THREE.SphereGeometry(0.1, 10, 8));
  for (const bx of [-3.15, 3.15]) {
    const bollard = new THREE.Mesh(bollardGeo, mats.oakDark);
    bollard.position.set(bx, 0.56, -1.05);
    bollard.castShadow = true;
    deckGroup.add(bollard);
    const cap = new THREE.Mesh(capGeo, mats.brass);
    cap.position.set(bx, 1.03, -1.05);
    deckGroup.add(cap);
  }

  // Standing leather & brass ground quiver showing remaining arrows
  const quiverGroup = new THREE.Group();
  quiverGroup.position.set(1.16, 0.16, -0.78);
  quiverGroup.rotation.z = -0.09;
  const qBody = new THREE.Mesh(track(new THREE.CylinderGeometry(0.125, 0.1, 0.62, 16)), mats.leather);
  qBody.position.y = 0.31;
  qBody.castShadow = true;
  quiverGroup.add(qBody);
  const qRim = new THREE.Mesh(track(new THREE.TorusGeometry(0.126, 0.015, 8, 18)), mats.brass);
  qRim.rotation.x = Math.PI / 2;
  qRim.position.y = 0.61;
  quiverGroup.add(qRim);
  const qBase = new THREE.Mesh(track(new THREE.CylinderGeometry(0.135, 0.145, 0.05, 16)), mats.oakDark);
  qBase.position.y = 0.025;
  quiverGroup.add(qBase);

  const quiverArrows: THREE.Group[] = [];
  for (let i = 0; i < 9; i++) {
    const built = buildArrowMesh(arrowGeo, mats, false);
    const a = built.group;
    const rad = i === 0 ? 0 : 0.062;
    const ang = (i / 8) * Math.PI * 2;
    a.position.set(Math.cos(ang) * rad, 0.06, Math.sin(ang) * rad);
    a.rotation.x = -Math.PI / 2 + Math.sin(ang) * 0.06;
    a.rotation.z = Math.cos(ang) * 0.06;
    quiverGroup.add(a);
    quiverArrows.push(a);
  }
  deckGroup.add(quiverGroup);
  scene.add(deckGroup);

  // Split-rail rustic timber fence lining fairway perimeter
  const postGeo = track(new THREE.BoxGeometry(0.15, 1.08, 0.15));
  const railGeo = track(new THREE.BoxGeometry(0.075, 0.095, 6.2));
  const postXs = [-11.0, 11.0];
  for (const fx of postXs) {
    for (let fz = -4; fz >= -68; fz -= 6) {
      const gy = groundHeightAt(fx, fz);
      const post = new THREE.Mesh(postGeo, mats.oakDark);
      post.position.set(fx, gy + 0.52, fz);
      post.castShadow = true;
      post.receiveShadow = true;
      scene.add(post);

      if (fz > -68) {
        for (const ry of [0.38, 0.78]) {
          const rail = new THREE.Mesh(railGeo, mats.oak);
          rail.position.set(fx, gy + ry, fz - 3);
          rail.castShadow = true;
          scene.add(rail);
        }
      }
    }
  }

  // Timber backstop retaining sleeper wall tucked into the northern berm
  const wallSleeperGeo = track(new THREE.BoxGeometry(22.6, 0.42, 0.36));
  for (let row = 0; row < 4; row++) {
    const sleeper = new THREE.Mesh(wallSleeperGeo, row % 2 === 0 ? mats.oakDark : mats.oak);
    sleeper.position.set(0, 0.21 + row * 0.41, -72.2 - row * 0.14);
    sleeper.receiveShadow = true;
    scene.add(sleeper);
  }

  // Crisp wooden distance marker placards
  const mPostGeo = track(new THREE.BoxGeometry(0.09, 0.68, 0.09));
  const mBoardGeo = track(new THREE.BoxGeometry(1.06, 0.52, 0.06));
  const mShadowGeo = track(new THREE.PlaneGeometry(1.2, 0.8));
  mShadowGeo.rotateX(-Math.PI / 2);

  for (const dist of [15, 25, 35, 45, 60]) {
    const dMap = tex.distanceMaps.get(dist)!;
    const faceMat = track(
      new THREE.MeshStandardMaterial({
        map: dMap,
        roughness: 0.62,
        metalness: 0.05,
      }),
    );
    for (const side of [-1, 1]) {
      const mx = side * 9.85;
      const mz = -dist;
      const gy = groundHeightAt(mx, mz);
      const marker = new THREE.Group();
      marker.position.set(mx, gy, mz);
      marker.rotation.y = side * -0.18;

      const post = new THREE.Mesh(mPostGeo, mats.oakDark);
      post.position.y = 0.34;
      post.castShadow = true;
      marker.add(post);

      const board = new THREE.Mesh(mBoardGeo, [
        mats.oakDark,
        mats.oakDark,
        mats.oakDark,
        mats.oakDark,
        faceMat,
        mats.oakDark,
      ]);
      board.position.y = 0.78;
      board.rotation.x = -0.16;
      board.castShadow = true;
      marker.add(board);

      const sh = new THREE.Mesh(mShadowGeo, mats.contactMat);
      sh.position.y = 0.028;
      marker.add(sh);

      scene.add(marker);
    }
  }

  // 6 composite wooden wind pennant poles lining the corridor
  const pennants: PennantEntity[] = [];
  const poleGeo = track(new THREE.CylinderGeometry(0.042, 0.064, 5.4, 10));
  const sleeveGeo = track(new THREE.CylinderGeometry(0.095, 0.115, 0.36, 10));
  const finialGeo = track(new THREE.SphereGeometry(0.09, 10, 8));
  const pShadowGeo = track(new THREE.PlaneGeometry(1.4, 1.4));
  pShadowGeo.rotateX(-Math.PI / 2);

  const pennantSpots: Array<[number, number]> = [
    [-9.4, -18],
    [9.4, -18],
    [-9.4, -36],
    [9.4, -36],
    [-9.4, -54],
    [9.4, -54],
  ];

  pennantSpots.forEach(([px, pz], idx) => {
    const gy = groundHeightAt(px, pz);
    const holder = new THREE.Group();
    holder.position.set(px, gy, pz);

    const sleeve = new THREE.Mesh(sleeveGeo, mats.iron);
    sleeve.position.y = 0.18;
    holder.add(sleeve);

    const pole = new THREE.Mesh(poleGeo, mats.oak);
    pole.position.y = 2.7;
    pole.castShadow = true;
    holder.add(pole);

    const finial = new THREE.Mesh(finialGeo, mats.brass);
    finial.position.y = 5.48;
    holder.add(finial);

    const sh = new THREE.Mesh(pShadowGeo, mats.contactMat);
    sh.position.y = 0.03;
    holder.add(sh);

    const pivot = new THREE.Group();
    pivot.position.y = 5.1;
    holder.add(pivot);

    // Tapered linen swallowtail flag extending along +X in pivot local frame
    const flagGeo = track(new THREE.PlaneGeometry(2.15, 0.54, 12, 2));
    flagGeo.translate(1.075, 0, 0);
    const fAttr = flagGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < fAttr.count; i++) {
      const fx = fAttr.getX(i);
      const fy = fAttr.getY(i);
      const u = fx / 2.15;
      fAttr.setY(i, fy * (1 - u * 0.72));
    }
    flagGeo.computeVertexNormals();
    const basePositions = new Float32Array(fAttr.array as Float32Array);

    const flagMesh = new THREE.Mesh(flagGeo, mats.linenMat);
    flagMesh.castShadow = true;
    pivot.add(flagMesh);

    pennants.push({
      pivot,
      geometry: flagGeo,
      basePositions,
      phaseOffset: idx * 1.17,
      currentYaw: 0,
    });

    scene.add(holder);
  });

  // Composite 4-part InstancedMesh alpine pine grove encircling the valley
  const treeCoords: Array<{ x: number; z: number; scale: number; rot: number; leanX: number; leanZ: number; tint: number }> = [];
  const treeRand = seededRandom(9001);
  let attempts = 0;
  while (treeCoords.length < 118 && attempts < 900) {
    attempts++;
    const x = (treeRand() * 2 - 1) * 76;
    const z = 8 - treeRand() * 116;
    // Keep shooting terrace & target corridor generously clear
    if (Math.abs(x) < 13.8 && z > -76) continue;
    if (Math.abs(x) < 17.5 && z > -22 && z < 10) continue;
    // Slight spacing check against recent placements
    let crowded = false;
    for (let j = Math.max(0, treeCoords.length - 36); j < treeCoords.length; j++) {
      const dx = treeCoords[j].x - x;
      const dz = treeCoords[j].z - z;
      if (dx * dx + dz * dz < 16) {
        crowded = true;
        break;
      }
    }
    if (crowded) continue;
    treeCoords.push({
      x,
      z,
      scale: 0.78 + treeRand() * 0.62,
      rot: treeRand() * Math.PI * 2,
      leanX: (treeRand() - 0.5) * 0.05,
      leanZ: (treeRand() - 0.5) * 0.05,
      tint: treeRand(),
    });
  }

  const trunkGeo = track(new THREE.CylinderGeometry(0.18, 0.34, 2.8, 7));
  trunkGeo.translate(0, 1.3, 0);
  const tier1Geo = track(new THREE.ConeGeometry(2.15, 4.1, 7));
  tier1Geo.translate(0, 3.85, 0);
  const tier2Geo = track(new THREE.ConeGeometry(1.68, 3.7, 7));
  tier2Geo.translate(0, 6.05, 0);
  const tier3Geo = track(new THREE.ConeGeometry(1.12, 3.0, 7));
  tier3Geo.translate(0, 8.05, 0);

  const trunkMat = track(new THREE.MeshStandardMaterial({ color: 0x5c4330, roughness: 0.95 }));
  const foliageMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.88, envMapIntensity: 0.32 }));

  const nTrees = treeCoords.length;
  const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, nTrees);
  const tier1 = new THREE.InstancedMesh(tier1Geo, foliageMat, nTrees);
  const tier2 = new THREE.InstancedMesh(tier2Geo, foliageMat, nTrees);
  const tier3 = new THREE.InstancedMesh(tier3Geo, foliageMat, nTrees);
  tier1.castShadow = true;
  tier2.castShadow = true;
  tier1.receiveShadow = true;
  tier2.receiveShadow = true;

  const pineDark = new THREE.Color(0x284733);
  const pineMid = new THREE.Color(0x345a3d);
  const pineWarm = new THREE.Color(0x416842);

  treeCoords.forEach((t, i) => {
    const gy = groundHeightAt(t.x, t.z);
    _v1.set(t.x, gy - 0.15, t.z);
    _scale.set(t.scale, t.scale * (0.94 + t.tint * 0.16), t.scale);

    _euler.set(t.leanX, t.rot, t.leanZ);
    _q1.setFromEuler(_euler);
    _mat4.compose(_v1, _q1, _scale);
    trunks.setMatrixAt(i, _mat4);
    tier1.setMatrixAt(i, _mat4);

    _euler.set(t.leanX, t.rot + 0.45, t.leanZ);
    _q1.setFromEuler(_euler);
    _mat4.compose(_v1, _q1, _scale);
    tier2.setMatrixAt(i, _mat4);

    _euler.set(t.leanX, t.rot + 0.92, t.leanZ);
    _q1.setFromEuler(_euler);
    _mat4.compose(_v1, _q1, _scale);
    tier3.setMatrixAt(i, _mat4);

    if (t.tint < 0.5) {
      _color.copy(pineDark).lerp(pineMid, t.tint * 2);
    } else {
      _color.copy(pineMid).lerp(pineWarm, (t.tint - 0.5) * 2);
    }
    tier1.setColorAt(i, _color);
    tier2.setColorAt(i, _color.clone().multiplyScalar(1.07));
    tier3.setColorAt(i, _color.clone().multiplyScalar(1.15));
  });

  for (const inst of [trunks, tier1, tier2, tier3]) {
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();
    scene.add(inst);
  }

  // Faceted weathered limestone boulders tucked along outer embankment
  const rockGeo = track(new THREE.DodecahedronGeometry(0.85, 0));
  const rockMat = track(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.94, envMapIntensity: 0.34 }));
  const rockCount = 34;
  const rocks = new THREE.InstancedMesh(rockGeo, rockMat, rockCount);
  const rockRand = seededRandom(4409);
  for (let i = 0; i < rockCount; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const isBack = i > 25;
    const rx = isBack ? (rockRand() * 2 - 1) * 28 : side * (12.8 + rockRand() * 20);
    const rz = isBack ? -74 - rockRand() * 12 : -8 - rockRand() * 64;
    const ry = groundHeightAt(rx, rz);
    const sx = 0.7 + rockRand() * 1.4;
    const sy = 0.45 + rockRand() * 0.75;
    const sz = 0.7 + rockRand() * 1.25;
    _v1.set(rx, ry + sy * 0.22, rz);
    _euler.set(rockRand() * 3, rockRand() * 3, rockRand() * 3);
    _q1.setFromEuler(_euler);
    _scale.set(sx, sy, sz);
    _mat4.compose(_v1, _q1, _scale);
    rocks.setMatrixAt(i, _mat4);
    const shade = 0.24 + rockRand() * 0.13;
    _color.setRGB(shade * 0.98, shade, shade * 0.94);
    rocks.setColorAt(i, _color);
  }
  rocks.instanceMatrix.needsUpdate = true;
  if (rocks.instanceColor) rocks.instanceColor.needsUpdate = true;
  rocks.computeBoundingSphere();
  rocks.receiveShadow = true;
  scene.add(rocks);

  return { pennants, quiverArrows };
}

// ============================================================================
// 5. MAIN SELF-CONTAINED APPLICATION & SIMULATION COMPONENT
// ============================================================================

interface EngineActions {
  startGame: () => void;
  nextRound: () => void;
  returnToTitle: () => void;
  restartRound: () => void;
  toggleGuide: () => void;
  toggleFollowCam: () => void;
  toggleMute: () => void;
}

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const actionsRef = useRef<EngineActions | null>(null);
  const feedbackTimerRef = useRef<number | null>(null);

  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<ShotFeedback | null>(null);
  const [hud, setHud] = useState<HudSnapshot>(() => {
    const first = getRoundConfig(1);
    return {
      phase: 'title',
      round: 1,
      roundTitle: first.title,
      nextRoundTitle: getRoundConfig(2).title,
      score: 0,
      bestScore: loadBestScore(),
      lastRunScore: null,
      arrowsLeft: first.arrows,
      arrowsTotal: first.arrows,
      targetsHit: 0,
      targetsTotal: first.targets.length,
      shotsFired: 0,
      shotsLanded: 0,
      roundBonus: 0,
      windX: 1.0,
      windZ: 0.1,
      windSpeed: 1.0,
      windLabel: 'Vers la droite',
      elevationDeg: 3.5,
      azimuthDeg: 0,
      drawPower: 0,
      isDrawing: false,
      guideEnabled: true,
      followCam: true,
      muted: false,
      fatigue: 0,
      inFlight: false,
    };
  });

  const pushFeedback = useCallback((item: Omit<ShotFeedback, 'id'>) => {
    if (feedbackTimerRef.current !== null) {
      window.clearTimeout(feedbackTimerRef.current);
    }
    setFeedback({ ...item, id: Date.now() + Math.random() });
    feedbackTimerRef.current = window.setTimeout(() => {
      setFeedback(null);
      feedbackTimerRef.current = null;
    }, 1850);
  }, []);

  useEffect(() => {
    const mount = canvasMountRef.current;
    if (!mount) return;

    const prefersReducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Detect software WebGL strictly from renderer string (never user-agent)
    let webglAvailable = true;
    const isSoftwareGl = (() => {
      try {
        const probe = document.createElement('canvas');
        const gl = probe.getContext('webgl2');
        if (!gl) {
          const gl1 = probe.getContext('webgl');
          if (!gl1) webglAvailable = false;
          gl1?.getExtension('WEBGL_lose_context')?.loseContext();
          return true;
        }
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
        const gpu = String(gl.getParameter(param));
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        webglAvailable = false;
        return true;
      }
    })();

    if (!webglAvailable) {
      setWebglError(
        'WebGL est indisponible dans ce navigateur. Activez l’accélération matérielle pour jouer.',
      );
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError('Impossible d’initialiser le rendu 3D WebGL.');
      return;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.96;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setSize(mount.clientWidth || window.innerWidth, mount.clientHeight || window.innerHeight);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    mount.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglError('Le contexte graphique 3D a été interrompu. Tentative de reprise…');
    };
    const onContextRestored = () => {
      setWebglError(null);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xd9e4e6);
    scene.fog = new THREE.FogExp2(0xd9e4e6, 0.0044);

    // Zero-dependency procedural studio environment map on every device
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmremGenerator.fromScene(roomEnv, 0.04);
    scene.environment = envRT.texture;
    roomEnv.dispose();
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(
      46,
      (mount.clientWidth || window.innerWidth) / (mount.clientHeight || window.innerHeight),
      0.08,
      360,
    );
    camera.position.copy(SHOOTER_EYE);
    scene.add(camera);

    // Warm key sun + cool hemisphere sky fill + subtle cool rim light
    const sunLight = new THREE.DirectionalLight(0xffecd0, 1.9);
    sunLight.position.set(38, 36, -16);
    sunLight.target.position.set(0, 0, -34);
    sunLight.castShadow = !isSoftwareGl;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 6;
    sunLight.shadow.camera.far = 148;
    sunLight.shadow.camera.left = -32;
    sunLight.shadow.camera.right = 32;
    sunLight.shadow.camera.top = 34;
    sunLight.shadow.camera.bottom = -58;
    sunLight.shadow.bias = -0.0004;
    sunLight.shadow.normalBias = 0.03;
    scene.add(sunLight);
    scene.add(sunLight.target);

    const hemiLight = new THREE.HemisphereLight(0xaad0f5, 0x454e34, 0.68);
    hemiLight.position.set(0, 60, 0);
    scene.add(hemiLight);

    const rimLight = new THREE.DirectionalLight(0xc2dcff, 0.38);
    rimLight.position.set(-28, 18, -76);
    scene.add(rimLight);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const textures = createProceduralTextures(maxAniso);
    const mats = createSharedMaterials(textures);
    const arrowGeo = createArrowGeometryPool();
    const envDisposables: Array<{ dispose: () => void }> = [];
    const { pennants, quiverArrows } = buildRangeEnvironment(
      scene,
      textures,
      mats,
      arrowGeo,
      envDisposables,
    );

    const bowRig = createRecurveBowRig(mats, arrowGeo);
    bowRig.root.position.set(0.24, -0.15, -0.58);
    camera.add(bowRig.root);

    // Trajectory preview dots (InstancedMesh, zero per-frame allocations)
    const previewGeo = new THREE.SphereGeometry(0.02, 8, 8);
    const previewMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.82,
      depthWrite: false,
    });
    const previewMesh = new THREE.InstancedMesh(previewGeo, previewMat, PREVIEW_DOT_COUNT);
    previewMesh.frustumCulled = false;
    previewMesh.visible = false;
    scene.add(previewMesh);

    // Impact burst particles (straw / gold sparkle / turf crumbs)
    const particleGeo = new THREE.BoxGeometry(0.048, 0.048, 0.048);
    const particleMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const particleMesh = new THREE.InstancedMesh(particleGeo, particleMat, MAX_PARTICLES);
    particleMesh.frustumCulled = false;
    scene.add(particleMesh);
    const particles: ParticleEntity[] = [];

    // Drifting sunlit airborne wind streaks moving with real wind vector
    const moteGeo = new THREE.BoxGeometry(0.32, 0.014, 0.014);
    const moteMat = new THREE.MeshBasicMaterial({
      color: 0xfbf7ea,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const moteMesh = new THREE.InstancedMesh(moteGeo, moteMat, WIND_MOTE_COUNT);
    moteMesh.frustumCulled = false;
    scene.add(moteMesh);
    const moteRand = seededRandom(7331);
    const motes = Array.from({ length: WIND_MOTE_COUNT }, () => ({
      x: (moteRand() * 2 - 1) * 16,
      y: 0.8 + moteRand() * 6.5,
      z: -3 - moteRand() * 64,
      speedMul: 0.78 + moteRand() * 0.55,
      phase: moteRand() * Math.PI * 2,
    }));

    const roundGroup = new THREE.Group();
    scene.add(roundGroup);
    let roundDisposables: Array<{ dispose: () => void }> = [];
    let targets: TargetEntity[] = [];
    let arrows: ArrowEntity[] = [];

    const audio = new ArcheryAudio();

    // Mutable simulation state stored outside React renders
    const state = {
      phase: 'title' as GamePhase,
      roundConfig: getRoundConfig(1),
      score: 0,
      bestScore: loadBestScore(),
      lastRunScore: null as number | null,
      arrowsLeft: 6,
      shotsFired: 0,
      shotsLanded: 0,
      roundBonus: 0,
      baseWindX: 1.0,
      baseWindZ: 0.1,
      windX: 1.0,
      windZ: 0.1,
      windSeed: 0,
      mouseNormX: 0,
      mouseNormY: 0.18,
      keyYawOffset: 0,
      keyPitchOffset: 0,
      targetYaw: 0,
      targetPitch: 0.06,
      yaw: 0,
      pitch: 0.06,
      swayX: 0,
      swayY: 0,
      isDrawing: false,
      drawPower: 0,
      fullHoldTime: 0,
      twangAmp: 0,
      twangPhase: 0,
      recoilKick: 0,
      guideEnabled: true,
      followCam: true,
      muted: false,
      elapsed: 0,
      physicsAccum: 0,
      pendingOutcome: null as null | { type: 'clear' | 'over'; timer: number },
      camMode: 'archer' as 'archer' | 'follow' | 'impact',
      followArrow: null as ArrowEntity | null,
      impactFocus: new THREE.Vector3(0, 1.7, -20),
      impactCamPos: new THREE.Vector3(0.9, 2.0, -14),
      impactTimer: 0,
      camPos: SHOOTER_EYE.clone(),
      camLook: new THREE.Vector3(0, 1.8, -28),
      camFov: 46,
      hudSyncAccum: 0,
      pointerTouchId: null as number | null,
      lastTouchX: 0,
      lastTouchY: 0,
    };

    const keysDown = new Set<string>();

    const clearRoundObjects = () => {
      for (const arrow of arrows) {
        arrow.group.parent?.remove(arrow.group);
        scene.remove(arrow.trailLine);
        arrow.trailLine.geometry.dispose();
        arrow.trailMat.dispose();
      }
      arrows = [];
      targets = [];
      while (roundGroup.children.length > 0) {
        roundGroup.remove(roundGroup.children[0]);
      }
      for (const item of roundDisposables) {
        item.dispose();
      }
      roundDisposables = [];
    };

    const updateQuiverVisual = () => {
      const visibleCount = Math.max(0, state.arrowsLeft - (state.phase === 'playing' && !state.followArrow ? 1 : 0));
      quiverArrows.forEach((mesh, idx) => {
        mesh.visible = idx < visibleCount;
      });
    };

    const rollWindForRound = (cfg: RoundConfig) => {
      const speed = THREE.MathUtils.lerp(cfg.windMin, cfg.windMax, Math.random());
      const crossSign = Math.random() < 0.5 ? -1 : 1;
      const depthRatio = (Math.random() * 2 - 1) * cfg.headwindFactor;
      const raw = Math.hypot(1, depthRatio);
      state.baseWindX = (crossSign / raw) * speed;
      state.baseWindZ = (depthRatio / raw) * speed;
      state.windX = state.baseWindX;
      state.windZ = state.baseWindZ;
      state.windSeed = Math.random() * 100;
    };

    const loadRound = (roundNum: number, resetScore: boolean) => {
      clearRoundObjects();
      const cfg = getRoundConfig(roundNum);
      state.roundConfig = cfg;
      state.arrowsLeft = cfg.arrows;
      state.roundBonus = 0;
      state.pendingOutcome = null;
      state.isDrawing = false;
      state.drawPower = 0;
      state.fullHoldTime = 0;
      state.camMode = 'archer';
      state.followArrow = null;
      state.impactTimer = 0;
      state.keyYawOffset = 0;
      state.keyPitchOffset = 0;

      if (resetScore) {
        state.score = 0;
        state.shotsFired = 0;
        state.shotsLanded = 0;
      }

      rollWindForRound(cfg);

      cfg.targets.forEach((bp, idx) => {
        const entity = buildTargetEntity(idx, bp, mats, roundDisposables);
        roundGroup.add(entity.railGroup);
        roundGroup.add(entity.anchorGroup);
        targets.push(entity);
      });

      // Aim gracefully toward the first target
      const first = cfg.targets[0];
      if (first) {
        state.targetYaw = THREE.MathUtils.clamp(Math.atan2(-first.x, first.z), -YAW_LIMIT, YAW_LIMIT);
        state.targetPitch = THREE.MathUtils.clamp(0.038 + first.z * 0.0014, PITCH_MIN, PITCH_MAX);
        state.yaw = state.targetYaw;
        state.pitch = state.targetPitch;
        state.mouseNormX = -state.targetYaw / 0.42;
        state.mouseNormY = (0.11 - state.targetPitch) / 0.25;
      }

      updateQuiverVisual();
      syncHudNow();
    };

    const syncHudNow = () => {
      const windSpeed = Math.hypot(state.windX, state.windZ);
      const targetsHit = targets.filter((t) => t.hit).length;
      setHud({
        phase: state.phase,
        round: state.roundConfig.round,
        roundTitle: state.roundConfig.title,
        nextRoundTitle: getRoundConfig(state.roundConfig.round + 1).title,
        score: state.score,
        bestScore: state.bestScore,
        lastRunScore: state.lastRunScore,
        arrowsLeft: state.arrowsLeft,
        arrowsTotal: state.roundConfig.arrows,
        targetsHit,
        targetsTotal: targets.length,
        shotsFired: state.shotsFired,
        shotsLanded: state.shotsLanded,
        roundBonus: state.roundBonus,
        windX: state.windX,
        windZ: state.windZ,
        windSpeed,
        windLabel: describeWindDirection(state.windX, state.windZ),
        elevationDeg: THREE.MathUtils.radToDeg(state.pitch + state.swayY),
        azimuthDeg: THREE.MathUtils.radToDeg(-(state.yaw + state.swayX)),
        drawPower: state.drawPower,
        isDrawing: state.isDrawing,
        guideEnabled: state.guideEnabled,
        followCam: state.followCam,
        muted: state.muted,
        fatigue: THREE.MathUtils.clamp((state.fullHoldTime - 1.6) / 3.0, 0, 1),
        inFlight: arrows.some((a) => a.state === 'flying'),
      });
    };

    const spawnBurst = (origin: THREE.Vector3, palette: number[], count: number, speedScale: number) => {
      for (let i = 0; i < count; i++) {
        if (particles.length >= MAX_PARTICLES) particles.shift();
        const angle = Math.random() * Math.PI * 2;
        const speed = (1.1 + Math.random() * 2.9) * speedScale;
        particles.push({
          pos: origin.clone(),
          vel: new THREE.Vector3(
            Math.cos(angle) * speed,
            0.9 + Math.random() * 2.6 * speedScale,
            0.8 + Math.random() * 2.4 * speedScale,
          ),
          life: 0,
          maxLife: 0.42 + Math.random() * 0.34,
          size: 0.65 + Math.random() * 0.95,
          color: new THREE.Color(palette[i % palette.length]),
        });
      }
    };

    const computeLaunchVectors = (
      power: number,
      outOrigin: THREE.Vector3,
      outVel: THREE.Vector3,
    ) => {
      const effYaw = state.yaw + state.swayX;
      const effPitch = state.pitch + state.swayY;
      _euler.set(effPitch, effYaw, 0, 'YXZ');
      _q1.setFromEuler(_euler);
      _forward.set(0, 0, -1).applyQuaternion(_q1);
      _right.set(1, 0, 0).applyQuaternion(_q1);
      _up.set(0, 1, 0).applyQuaternion(_q1);

      outOrigin
        .copy(SHOOTER_EYE)
        .addScaledVector(_right, 0.055)
        .addScaledVector(_up, -0.052)
        .addScaledVector(_forward, 0.56);

      const speed = THREE.MathUtils.lerp(MIN_ARROW_SPEED, MAX_ARROW_SPEED, power);
      outVel.copy(_forward).multiplyScalar(speed);
    };

    const fireArrow = (power: number) => {
      if (state.phase !== 'playing' || state.arrowsLeft <= 0 || state.pendingOutcome) return;

      const built = buildArrowMesh(arrowGeo, mats, !isSoftwareGl);
      const origin = new THREE.Vector3();
      const vel = new THREE.Vector3();
      computeLaunchVectors(power, origin, vel);

      built.group.position.copy(origin);
      _v1.copy(vel).normalize();
      built.group.quaternion.setFromUnitVectors(_arrowDirRef, _v1);
      scene.add(built.group);

      const trailPositions = new Float32Array(TRAIL_MAX_POINTS * 3);
      trailPositions[0] = origin.x - _v1.x * 0.84;
      trailPositions[1] = origin.y - _v1.y * 0.84;
      trailPositions[2] = origin.z - _v1.z * 0.84;
      const trailGeo = new THREE.BufferGeometry();
      trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
      trailGeo.setDrawRange(0, 1);
      const trailMat = new THREE.LineBasicMaterial({
        color: 0xfbf5e2,
        transparent: true,
        opacity: 0.62,
        depthWrite: false,
      });
      const trailLine = new THREE.Line(trailGeo, trailMat);
      trailLine.frustumCulled = false;
      scene.add(trailLine);

      const entity: ArrowEntity = {
        group: built.group,
        shaftGroup: built.shaftGroup,
        pos: origin.clone(),
        prevPos: origin.clone(),
        vel,
        state: 'flying',
        flightTime: 0,
        wobbleAmp: 0,
        wobblePhase: 0,
        wobbleAxisX: 1,
        wobbleAxisY: 0,
        trailLine,
        trailMat,
        trailPositions,
        trailCount: 1,
        trailSampleAccum: 0,
        trailOpacity: 0.62,
        launchDistOrigin: origin.clone(),
      };

      arrows.push(entity);
      state.arrowsLeft -= 1;
      state.shotsFired += 1;
      state.twangAmp = 0.45 + power * 0.65;
      state.twangPhase = 0;
      state.recoilKick = 0.025 + power * 0.032;

      if (state.followCam && !prefersReducedMotion) {
        state.camMode = 'follow';
        state.followArrow = entity;
      }

      audio.playRelease(power);
      updateQuiverVisual();
      syncHudNow();
    };

    const checkRoundResolution = () => {
      if (state.phase !== 'playing' || state.pendingOutcome) return;
      const allHit = targets.length > 0 && targets.every((t) => t.hit);
      if (allHit) {
        const bonus = state.arrowsLeft * 50;
        state.roundBonus = bonus;
        state.score += bonus;
        if (state.score > state.bestScore) {
          state.bestScore = state.score;
          saveBestScore(state.bestScore);
        }
        state.pendingOutcome = { type: 'clear', timer: 0.95 };
        audio.playRoundClear();
        syncHudNow();
        return;
      }

      const anyFlying = arrows.some((a) => a.state === 'flying');
      if (state.arrowsLeft <= 0 && !anyFlying) {
        state.lastRunScore = state.score;
        if (state.score > state.bestScore) {
          state.bestScore = state.score;
          saveBestScore(state.bestScore);
        }
        state.pendingOutcome = { type: 'over', timer: 0.95 };
        audio.playGameOver();
        syncHudNow();
      }
    };

    const handleArrowStickInTarget = (
      arrow: ArrowEntity,
      target: TargetEntity,
      hitWorld: THREE.Vector3,
      localX: number,
      localY: number,
    ) => {
      arrow.state = 'stuck';
      arrow.wobbleAmp = 0.052;
      arrow.wobblePhase = 0;
      const angle = Math.random() * Math.PI * 2;
      arrow.wobbleAxisX = Math.cos(angle);
      arrow.wobbleAxisY = Math.sin(angle);

      // Push tip neatly into straw boss and re-parent to follow moving targets
      _v1.copy(arrow.vel).normalize();
      hitWorld.addScaledVector(_v1, 0.2);
      target.buttGroup.updateMatrixWorld(true);
      _mat4Inv.copy(target.buttGroup.matrixWorld).invert();
      arrow.group.position.copy(hitWorld).applyMatrix4(_mat4Inv);
      target.buttGroup.getWorldQuaternion(_q2).invert();
      _q1.setFromUnitVectors(_arrowDirRef, _v1);
      arrow.group.quaternion.copy(_q2).multiply(_q1);
      target.buttGroup.add(arrow.group);

      const radial = Math.hypot(localX, localY);
      const rNorm = THREE.MathUtils.clamp(radial / target.blueprint.radius, 0, 1);
      const ring = evaluateRingScore(rNorm);
      const distMeters = Math.round(hitWorld.distanceTo(arrow.launchDistOrigin));

      const isFirstHit = !target.hit;
      target.hit = true;
      target.hitCount += 1;
      target.recoilVel = -1.65;

      // Update status indicator on top of butt to calm brushed gold
      target.flagMat.color.setHex(0xdcb34e);
      target.flagMat.emissive.setHex(0x45350f);
      target.flagMat.emissiveIntensity = 0.25;

      // Impact pulse ring on exact hit location
      target.ringPulseMesh.position.set(localX, localY, TARGET_FACE_LOCAL_Z + 0.016);
      target.ringPulseMat.color.setHex(ring.tone === 'gold' ? 0xffe27a : 0xf5f1e4);
      target.ringPulseAge = 0;

      const motionBonus = isFirstHit && target.blueprint.motion !== 'static' ? 25 : 0;
      const distBonus = isFirstHit && distMeters >= 40 ? 20 : 0;
      const rawPoints = ring.basePoints + motionBonus + distBonus;
      const earned = isFirstHit ? rawPoints : Math.round(ring.basePoints * 0.5);

      state.score += earned;
      state.shotsLanded += 1;
      if (state.score > state.bestScore) {
        state.bestScore = state.score;
        saveBestScore(state.bestScore);
      }

      const detailParts = [`${distMeters} m`];
      if (!isFirstHit) {
        detailParts.push('Cible déjà validée');
      } else {
        if (motionBonus > 0) detailParts.push('Mobile +25');
        if (distBonus > 0) detailParts.push('Portée +20');
      }

      pushFeedback({
        label: ring.label,
        points: earned,
        detail: detailParts.join(' · '),
        tone: isFirstHit ? ring.tone : 'muted',
      });

      const burstPalette =
        ring.tone === 'gold'
          ? [0xf4c84d, 0xfff1b8, 0xd8b057]
          : [0xe3c681, 0xc79e54, 0xf3efe4];
      spawnBurst(
        hitWorld.clone().addScaledVector(_v1, -0.2),
        burstPalette,
        ring.tone === 'gold' ? 20 : 12,
        ring.tone === 'gold' ? 1.15 : 0.85,
      );

      audio.playTargetHit(ring.tone === 'gold' && isFirstHit);

      if (state.followArrow === arrow && state.followCam && !prefersReducedMotion) {
        state.camMode = 'impact';
        state.followArrow = null;
        state.impactTimer = 0.82;
        state.impactFocus.set(target.currentX, target.currentY, target.currentZ + 0.15);
        const sideSign = target.currentX >= 0 ? -1 : 1;
        state.impactCamPos.set(
          target.currentX + sideSign * 1.15,
          Math.max(1.25, target.currentY + 0.25),
          target.currentZ + Math.max(3.6, target.blueprint.radius * 4.7),
        );
      }

      updateQuiverVisual();
      checkRoundResolution();
      syncHudNow();
    };

    const stepTargets = (elapsed: number, dt: number) => {
      for (const t of targets) {
        const bp = t.blueprint;
        const gy = groundHeightAt(bp.x, -bp.z);
        let x = bp.x;
        let yOffset = 0;

        if (bp.motion === 'horizontal') {
          x = bp.x + Math.sin(elapsed * bp.speed + bp.phase) * bp.amplitude;
        } else if (bp.motion === 'vertical') {
          yOffset = Math.sin(elapsed * bp.speed + bp.phase) * bp.amplitude;
        }

        // Damped impact kick spring
        const springK = 140;
        const dampC = 14;
        const acc = -springK * t.recoil - dampC * t.recoilVel;
        t.recoilVel += acc * dt;
        t.recoil += t.recoilVel * dt;

        t.anchorGroup.position.set(x, gy, -bp.z);
        t.buttGroup.position.set(0, bp.baseY + yOffset, 0.02 + t.recoil * 0.08);
        t.buttGroup.rotation.x = t.recoil * 0.16;

        t.currentX = x;
        t.currentY = gy + bp.baseY + yOffset;
        t.currentZ = -bp.z + 0.02 + t.recoil * 0.08;

        // Flip top indicator banner down smoothly once validated
        const targetFlagRot = t.hit ? -Math.PI * 0.68 : Math.sin(elapsed * 2.8 + t.id) * 0.08;
        t.flagPivot.rotation.x = THREE.MathUtils.damp(t.flagPivot.rotation.x, targetFlagRot, 8, dt);
        if (!t.hit) {
          t.flagPivot.rotation.y = elapsed * 1.6 + t.id;
        }

        // Expanding translucent impact halo
        if (t.ringPulseAge < 0.55) {
          t.ringPulseAge += dt;
          const p = THREE.MathUtils.clamp(t.ringPulseAge / 0.55, 0, 1);
          const eased = 1 - Math.pow(1 - p, 3);
          const sc = 0.7 + eased * 4.4;
          t.ringPulseMesh.scale.set(sc, sc, 1);
          t.ringPulseMat.opacity = (1 - p) * 0.85;
          t.ringPulseMesh.visible = true;
        } else {
          t.ringPulseMesh.visible = false;
        }
      }
    };

    const stepArrowPhysics = (subDt: number) => {
      _windVec.set(state.windX, 0, state.windZ);

      for (const arrow of arrows) {
        if (arrow.state !== 'flying') continue;
        arrow.prevPos.copy(arrow.pos);
        stepBallistics(arrow.pos, arrow.vel, _windVec, subDt);
        arrow.flightTime += subDt;

        // Check swept intersection with each target front disc
        let struck = false;
        for (const t of targets) {
          const faceZ = t.currentZ + TARGET_FACE_LOCAL_Z;
          if (arrow.prevPos.z >= faceZ && arrow.pos.z <= faceZ) {
            const denom = arrow.prevPos.z - arrow.pos.z;
            const frac = denom > 1e-6 ? (arrow.prevPos.z - faceZ) / denom : 0;
            const hx = THREE.MathUtils.lerp(arrow.prevPos.x, arrow.pos.x, frac);
            const hy = THREE.MathUtils.lerp(arrow.prevPos.y, arrow.pos.y, frac);
            const dx = hx - t.currentX;
            const dy = hy - t.currentY;
            if (Math.hypot(dx, dy) <= t.blueprint.radius * 1.04) {
              handleArrowStickInTarget(arrow, t, new THREE.Vector3(hx, hy, faceZ), dx, dy);
              struck = true;
              break;
            }
          }
        }
        if (struck) continue;

        // Ground collision
        const gy = groundHeightAt(arrow.pos.x, arrow.pos.z);
        if (arrow.pos.y <= gy + 0.03) {
          arrow.state = 'stuck';
          arrow.pos.y = gy + 0.02;
          _v1.copy(arrow.vel).normalize();
          arrow.pos.addScaledVector(_v1, 0.24);
          arrow.group.position.copy(arrow.pos);
          arrow.group.quaternion.setFromUnitVectors(_arrowDirRef, _v1);
          arrow.wobbleAmp = 0.035;
          arrow.wobblePhase = 0;

          const distM = Math.round(arrow.pos.distanceTo(arrow.launchDistOrigin));
          pushFeedback({
            label: 'Manqué',
            points: 0,
            detail: `Sol à ${distM} m`,
            tone: 'miss',
          });
          spawnBurst(
            arrow.pos.clone().setY(gy + 0.08),
            [0x5d7a47, 0x725b3e, 0x90a367],
            10,
            0.7,
          );
          audio.playTurfHit();

          if (state.followArrow === arrow) {
            state.followArrow = null;
            state.camMode = 'archer';
          }
          updateQuiverVisual();
          checkRoundResolution();
          syncHudNow();
          continue;
        }

        // Far boundary expiration guard
        if (arrow.flightTime > 5.2 || arrow.pos.z < -128 || Math.abs(arrow.pos.x) > 68) {
          arrow.state = 'expired';
          arrow.group.visible = false;
          pushFeedback({
            label: 'Hors limite',
            points: 0,
            detail: 'Flèche perdue',
            tone: 'miss',
          });
          if (state.followArrow === arrow) {
            state.followArrow = null;
            state.camMode = 'archer';
          }
          updateQuiverVisual();
          checkRoundResolution();
          syncHudNow();
          continue;
        }

        // Orient flying shaft strictly tangent to velocity vector
        arrow.group.position.copy(arrow.pos);
        if (arrow.vel.lengthSq() > 0.01) {
          _v1.copy(arrow.vel).normalize();
          arrow.group.quaternion.setFromUnitVectors(_arrowDirRef, _v1);
        }
      }
    };

    const updateTrajectoryPreview = () => {
      const canShow =
        state.phase === 'playing' &&
        state.guideEnabled &&
        state.arrowsLeft > 0 &&
        !state.pendingOutcome &&
        state.camMode === 'archer';

      if (!canShow) {
        previewMesh.visible = false;
        return;
      }

      previewMesh.visible = true;
      const previewPower = state.isDrawing ? Math.max(0.16, state.drawPower) : 0.78;
      const maxTime = state.roundConfig.previewSeconds * (state.isDrawing ? 1.0 : 0.62);
      const stepDt = maxTime / PREVIEW_DOT_COUNT;

      computeLaunchVectors(previewPower, _simPos, _simVel);
      // Show gravity-true initial arc with subtle early wind bend so wind skill stays meaningful
      _windVec.set(state.windX * 0.35, 0, state.windZ * 0.35);

      previewMat.opacity = state.isDrawing ? 0.82 : 0.34;
      const baseHex = previewPower >= 0.9 && state.isDrawing ? 0xf6c95b : 0xfbf7ec;

      for (let i = 0; i < PREVIEW_DOT_COUNT; i++) {
        stepBallistics(_simPos, _simVel, _windVec, stepDt);
        const u = (i + 1) / PREVIEW_DOT_COUNT;
        const distFromEye = _simPos.distanceTo(SHOOTER_EYE);
        const gy = groundHeightAt(_simPos.x, _simPos.z);
        if (_simPos.y <= gy + 0.05 || distFromEye < 3.6) {
          _scale.set(0.0001, 0.0001, 0.0001);
        } else {
          // Subtle constant-angular-size pearl bead tapering elegantly along the predicted arc
          const radiusScale =
            Math.min(3.4, distFromEye * 0.095) * (1 - u * 0.45) * (state.isDrawing ? 1.0 : 0.72);
          _scale.setScalar(radiusScale);
        }
        _q1.identity();
        _mat4.compose(_simPos, _q1, _scale);
        previewMesh.setMatrixAt(i, _mat4);

        _color.setHex(baseHex).multiplyScalar(1 - u * 0.25);
        previewMesh.setColorAt(i, _color);
      }
      previewMesh.instanceMatrix.needsUpdate = true;
      if (previewMesh.instanceColor) previewMesh.instanceColor.needsUpdate = true;
    };

    const updateWindVisuals = (elapsed: number, dt: number) => {
      const windSpeed = Math.hypot(state.windX, state.windZ);
      const targetYaw = Math.atan2(-state.windZ, state.windX);
      const tautness = THREE.MathUtils.clamp(windSpeed / 5.5, 0.14, 1);

      for (const p of pennants) {
        let diff = targetYaw - p.currentYaw;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        p.currentYaw += diff * (1 - Math.exp(-3.4 * dt));
        p.pivot.rotation.y = p.currentYaw;

        const attr = p.geometry.attributes.position as THREE.BufferAttribute;
        const base = p.basePositions;
        const waveFreq = 5.0 + windSpeed * 2.1;
        const waveAmp = 0.05 + Math.min(0.22, windSpeed * 0.028);
        const droop = (1 - tautness) * 0.72;

        for (let i = 0; i < attr.count; i++) {
          const bx = base[i * 3];
          const by = base[i * 3 + 1];
          const u = bx / 2.15;
          const ripple = Math.sin(u * 6.8 - elapsed * waveFreq + p.phaseOffset) * waveAmp * u;
          attr.setXYZ(i, bx * (0.76 + tautness * 0.24), by - droop * u * u + ripple * 0.28, ripple);
        }
        attr.needsUpdate = true;
      }

      // Drifting airborne wind motes
      const moteYaw = Math.atan2(-state.windZ, state.windX);
      _euler.set(0, moteYaw, 0);
      _q1.setFromEuler(_euler);
      const streakLen = 0.55 + Math.min(2.6, windSpeed * 0.36);
      const vx = state.windX * 1.45 + (windSpeed < 0.2 ? 0.35 : 0);
      const vz = state.windZ * 1.45;

      for (let i = 0; i < motes.length; i++) {
        const m = motes[i];
        m.x += vx * m.speedMul * dt;
        m.z += vz * m.speedMul * dt;
        m.y += Math.sin(elapsed * 1.3 + m.phase) * 0.14 * dt;

        if (m.x > 16) m.x -= 32;
        if (m.x < -16) m.x += 32;
        if (m.z > -2) m.z -= 66;
        if (m.z < -68) m.z += 66;
        if (m.y < 0.6) m.y = 6.2;

        _v1.set(m.x, m.y, m.z);
        _scale.set(streakLen * m.speedMul, 1, 1);
        _mat4.compose(_v1, _q1, _scale);
        moteMesh.setMatrixAt(i, _mat4);
      }
      moteMesh.instanceMatrix.needsUpdate = true;
    };

    const updateParticles = (dt: number) => {
      for (let i = particles.length - 1; i >= 0; i--) {
        const p = particles[i];
        p.life += dt;
        if (p.life >= p.maxLife) {
          particles.splice(i, 1);
          continue;
        }
        p.vel.y -= GRAVITY * 0.72 * dt;
        p.pos.addScaledVector(p.vel, dt);
      }

      _q1.identity();
      for (let i = 0; i < MAX_PARTICLES; i++) {
        if (i < particles.length) {
          const p = particles[i];
          const remain = 1 - p.life / p.maxLife;
          _scale.setScalar(p.size * remain);
          _mat4.compose(p.pos, _q1, _scale);
          particleMesh.setMatrixAt(i, _mat4);
          particleMesh.setColorAt(i, p.color);
        } else {
          _v1.set(0, -50, 0);
          _scale.setScalar(0.0001);
          _mat4.compose(_v1, _q1, _scale);
          particleMesh.setMatrixAt(i, _mat4);
        }
      }
      particleMesh.instanceMatrix.needsUpdate = true;
      if (particleMesh.instanceColor) particleMesh.instanceColor.needsUpdate = true;
    };

    // Start on lively showcase title range
    loadRound(1, true);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    // Public UI action bindings (stored in ref so canvas never remounts)
    actionsRef.current = {
      startGame: () => {
        audio.unlock();
        setFeedback(null);
        state.phase = 'playing';
        loadRound(1, true);
      },
      nextRound: () => {
        audio.unlock();
        setFeedback(null);
        state.phase = 'playing';
        loadRound(state.roundConfig.round + 1, false);
      },
      returnToTitle: () => {
        setFeedback(null);
        state.phase = 'title';
        loadRound(1, true);
      },
      restartRound: () => {
        audio.unlock();
        setFeedback(null);
        state.phase = 'playing';
        loadRound(state.roundConfig.round, false);
      },
      toggleGuide: () => {
        state.guideEnabled = !state.guideEnabled;
        syncHudNow();
      },
      toggleFollowCam: () => {
        state.followCam = !state.followCam;
        if (!state.followCam) {
          state.followArrow = null;
          state.camMode = 'archer';
        }
        syncHudNow();
      },
      toggleMute: () => {
        state.muted = !state.muted;
        audio.setMuted(state.muted);
        syncHudNow();
      },
    };

    // Input listeners bound cleanly to canvas / window
    const dom = renderer.domElement;

    const beginDraw = () => {
      if (state.phase !== 'playing' || state.arrowsLeft <= 0 || state.pendingOutcome) return;
      audio.unlock();
      // Snap back promptly if lingering on prior shot impact
      if (state.camMode === 'impact') {
        state.camMode = 'archer';
        state.impactTimer = 0;
      }
      if (state.camMode === 'follow' && state.followArrow) {
        state.followArrow = null;
        state.camMode = 'archer';
      }
      state.isDrawing = true;
      state.drawPower = 0.04;
      state.fullHoldTime = 0;
    };

    const endDraw = (release: boolean) => {
      if (!state.isDrawing) return;
      const pwr = state.drawPower;
      state.isDrawing = false;
      state.drawPower = 0;
      state.fullHoldTime = 0;
      if (release && pwr >= MIN_RELEASE_POWER) {
        fireArrow(pwr);
      } else {
        syncHudNow();
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (state.phase !== 'playing') return;
      if (e.pointerType === 'touch') {
        if (state.pointerTouchId !== e.pointerId) return;
        const dx = e.clientX - state.lastTouchX;
        const dy = e.clientY - state.lastTouchY;
        state.lastTouchX = e.clientX;
        state.lastTouchY = e.clientY;
        state.keyYawOffset = THREE.MathUtils.clamp(state.keyYawOffset - dx * 0.0022, -YAW_LIMIT, YAW_LIMIT);
        state.keyPitchOffset = THREE.MathUtils.clamp(state.keyPitchOffset - dy * 0.0018, PITCH_MIN - 0.1, PITCH_MAX);
        return;
      }
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      state.mouseNormX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      state.mouseNormY = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    };

    const onPointerDown = (e: PointerEvent) => {
      if (state.phase !== 'playing') return;
      if (e.button === 2) {
        endDraw(false);
        return;
      }
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      if (e.pointerType === 'touch') {
        state.pointerTouchId = e.pointerId;
        state.lastTouchX = e.clientX;
        state.lastTouchY = e.clientY;
        dom.setPointerCapture(e.pointerId);
      }
      beginDraw();
    };

    const onPointerUp = (e: PointerEvent) => {
      if (e.pointerType === 'touch' && state.pointerTouchId === e.pointerId) {
        state.pointerTouchId = null;
      }
      if (e.button === 0 || e.pointerType !== 'mouse') {
        endDraw(true);
      }
    };

    const onContextMenu = (e: MouseEvent) => {
      if (state.phase === 'playing') {
        e.preventDefault();
        endDraw(false);
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const code = e.code;
      if (
        code === 'Space' ||
        code === 'ArrowUp' ||
        code === 'ArrowDown' ||
        code === 'ArrowLeft' ||
        code === 'ArrowRight'
      ) {
        e.preventDefault();
      }
      keysDown.add(code);

      if (e.repeat) return;
      if (code === 'Space') {
        if (state.phase === 'playing') beginDraw();
      } else if (code === 'Escape') {
        endDraw(false);
      } else if (code === 'KeyG') {
        actionsRef.current?.toggleGuide();
      } else if (code === 'KeyC') {
        actionsRef.current?.toggleFollowCam();
      } else if (code === 'KeyM') {
        actionsRef.current?.toggleMute();
      } else if (code === 'KeyH') {
        setDockCollapsed((prev) => !prev);
      } else if (code === 'KeyR' && state.phase === 'playing') {
        actionsRef.current?.restartRound();
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      keysDown.delete(e.code);
      if (e.code === 'Space') {
        endDraw(true);
      }
    };

    const onWindowBlur = () => {
      keysDown.clear();
      endDraw(false);
    };

    const onResize = () => {
      const w = mount.clientWidth || window.innerWidth;
      const h = mount.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
      renderer.setSize(w, h);
    };

    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('contextmenu', onContextMenu);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onWindowBlur);
    window.addEventListener('resize', onResize);

    // Frame loop with software-WebGL fenceSync pacing
    let frameId = 0;
    let disposed = false;
    let lastPerf = performance.now();

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (typeof gl.fenceSync === 'function') {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          if (disposed) {
            if (sync) gl.deleteSync(sync);
            return;
          }
          const status = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (status === gl.UNSIGNALED) {
            frameId = window.setTimeout(poll, 5);
          } else {
            if (sync) gl.deleteSync(sync);
            frameId = window.setTimeout(cb, 80);
          }
        };
        frameId = window.setTimeout(poll, 5);
      } else {
        gl.finish();
        frameId = window.setTimeout(cb, 80);
      }
    };

    const tick = () => {
      if (disposed) return;
      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - lastPerf) / 1000));
      lastPerf = now;
      state.elapsed += dt;

      // Gentle live wind gust oscillation around base vector
      const g = state.roundConfig.gustStrength;
      state.windX =
        state.baseWindX +
        Math.sin(state.elapsed * 0.58 + state.windSeed) * g * 0.65 +
        Math.sin(state.elapsed * 1.42 + state.windSeed * 1.7) * g * 0.35;
      state.windZ =
        state.baseWindZ +
        Math.cos(state.elapsed * 0.46 + state.windSeed * 0.8) * g * 0.35;

      // Keyboard fine aim trim (WASD / ZQSD / Arrows)
      if (state.phase === 'playing') {
        const trimSpeed = state.isDrawing ? 0.22 : 0.42;
        if (keysDown.has('ArrowLeft') || keysDown.has('KeyA') || keysDown.has('KeyQ')) {
          state.keyYawOffset += trimSpeed * dt;
        }
        if (keysDown.has('ArrowRight') || keysDown.has('KeyD')) {
          state.keyYawOffset -= trimSpeed * dt;
        }
        if (keysDown.has('ArrowUp') || keysDown.has('KeyW') || keysDown.has('KeyZ')) {
          state.keyPitchOffset += trimSpeed * 0.78 * dt;
        }
        if (keysDown.has('ArrowDown') || keysDown.has('KeyS')) {
          state.keyPitchOffset -= trimSpeed * 0.78 * dt;
        }
        state.keyYawOffset = THREE.MathUtils.clamp(state.keyYawOffset, -0.5, 0.5);
        state.keyPitchOffset = THREE.MathUtils.clamp(state.keyPitchOffset, -0.3, 0.38);

        state.targetYaw = THREE.MathUtils.clamp(
          -state.mouseNormX * 0.42 + state.keyYawOffset,
          -YAW_LIMIT,
          YAW_LIMIT,
        );
        state.targetPitch = THREE.MathUtils.clamp(
          0.11 - state.mouseNormY * 0.25 + state.keyPitchOffset,
          PITCH_MIN,
          PITCH_MAX,
        );

        const dampRate = state.isDrawing ? 10.5 : 13.5;
        state.yaw = THREE.MathUtils.damp(state.yaw, state.targetYaw, dampRate, dt);
        state.pitch = THREE.MathUtils.damp(state.pitch, state.targetPitch, dampRate, dt);

        if (state.isDrawing) {
          state.drawPower = Math.min(1, state.drawPower + dt / DRAW_DURATION_SEC);
          if (state.drawPower < 0.99) {
            audio.playDrawTick(state.drawPower);
          } else {
            state.fullHoldTime += dt;
          }
        }

        // Subtle organic arm-breathing fatigue sway after prolonged full draw
        const fatigue = THREE.MathUtils.clamp((state.fullHoldTime - 1.6) / 3.0, 0, 1);
        const swayAmp = state.isDrawing ? 0.0008 + fatigue * 0.0052 : 0.0004;
        state.swayX = Math.sin(state.elapsed * 2.15) * swayAmp;
        state.swayY = Math.sin(state.elapsed * 3.1 + 0.8) * swayAmp * 0.78;
      }

      // Bowstring twang & recoil release decay
      if (state.twangAmp > 0.001) {
        state.twangPhase += dt * 48;
        state.twangAmp *= Math.exp(-9.5 * dt);
      } else {
        state.twangAmp = 0;
      }
      state.recoilKick *= Math.exp(-11 * dt);

      // Fixed-timestep ballistic substeps
      state.physicsAccum = Math.min(0.06, state.physicsAccum + dt);
      while (state.physicsAccum >= FIXED_PHYSICS_DT) {
        stepTargets(state.elapsed, FIXED_PHYSICS_DT);
        stepArrowPhysics(FIXED_PHYSICS_DT);
        state.physicsAccum -= FIXED_PHYSICS_DT;
      }

      // Update arrow shaft impact wobble & fading flight ribbons
      for (const a of arrows) {
        if (a.state === 'flying') {
          a.trailSampleAccum += dt;
          if (a.trailSampleAccum >= 0.014 && a.trailCount < TRAIL_MAX_POINTS) {
            a.trailSampleAccum = 0;
            const i3 = a.trailCount * 3;
            _v1.copy(a.vel).normalize();
            a.trailPositions[i3] = a.pos.x - _v1.x * 0.84;
            a.trailPositions[i3 + 1] = a.pos.y - _v1.y * 0.84;
            a.trailPositions[i3 + 2] = a.pos.z - _v1.z * 0.84;
            a.trailCount += 1;
            a.trailLine.geometry.setDrawRange(0, a.trailCount);
            (a.trailLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          }
        } else {
          if (a.wobbleAmp > 0.0006) {
            a.wobblePhase += dt * 56;
            a.wobbleAmp *= Math.exp(-8.2 * dt);
            const w = Math.sin(a.wobblePhase) * a.wobbleAmp;
            a.shaftGroup.rotation.x = w * a.wobbleAxisX;
            a.shaftGroup.rotation.y = w * a.wobbleAxisY;
          } else {
            a.shaftGroup.rotation.set(0, 0, 0);
          }
          if (a.trailOpacity > 0) {
            a.trailOpacity = Math.max(0, a.trailOpacity - dt * 0.42);
            a.trailMat.opacity = a.trailOpacity;
            a.trailLine.visible = a.trailOpacity > 0.01;
          }
        }
      }

      updateWindVisuals(state.elapsed, dt);
      updateParticles(dt);
      updateTrajectoryPreview();

      // Pending round clear / game over transition delay
      if (state.pendingOutcome) {
        state.pendingOutcome.timer -= dt;
        if (state.pendingOutcome.timer <= 0) {
          const outcome = state.pendingOutcome.type;
          state.pendingOutcome = null;
          state.phase = outcome === 'clear' ? 'round_clear' : 'game_over';
          state.camMode = 'archer';
          state.followArrow = null;
          syncHudNow();
        }
      }

      // Camera choreography
      if (state.phase === 'title') {
        bowRig.root.visible = false;
        const sway = prefersReducedMotion ? 0 : Math.sin(state.elapsed * 0.19);
        const bob = prefersReducedMotion ? 0 : Math.cos(state.elapsed * 0.27) * 0.16;
        _v1.set(3.2 + sway * 3.8, 2.35 + bob, -4.8 + Math.abs(sway) * 1.2);
        _v2.set(-0.2, 2.65, -28);
        state.camPos.lerp(_v1, 1 - Math.exp(-3 * dt));
        state.camLook.lerp(_v2, 1 - Math.exp(-3 * dt));
        camera.position.copy(state.camPos);
        camera.lookAt(state.camLook);
        state.camFov = THREE.MathUtils.damp(state.camFov, 45, 4, dt);
      } else if (state.camMode === 'follow' && state.followArrow && state.followArrow.state === 'flying') {
        bowRig.root.visible = false;
        const a = state.followArrow;
        _v3.copy(a.vel).normalize();
        _v1.copy(a.pos).addScaledVector(_v3, -3.4).addScaledVector(_worldUp, 0.48);
        _v1.y = Math.max(groundHeightAt(_v1.x, _v1.z) + 0.55, _v1.y);
        _v2.copy(a.pos).addScaledVector(_v3, 7.5);
        state.camPos.lerp(_v1, 1 - Math.exp(-10 * dt));
        state.camLook.lerp(_v2, 1 - Math.exp(-12 * dt));
        camera.position.copy(state.camPos);
        camera.lookAt(state.camLook);
        state.camFov = THREE.MathUtils.damp(state.camFov, 40, 6, dt);
      } else if (state.camMode === 'impact') {
        bowRig.root.visible = false;
        state.impactTimer -= dt;
        state.camPos.lerp(state.impactCamPos, 1 - Math.exp(-6.5 * dt));
        state.camLook.lerp(state.impactFocus, 1 - Math.exp(-8 * dt));
        camera.position.copy(state.camPos);
        camera.lookAt(state.camLook);
        state.camFov = THREE.MathUtils.damp(state.camFov, 32, 6, dt);
        if (state.impactTimer <= 0) {
          state.camMode = 'archer';
        }
      } else {
        bowRig.root.visible = state.phase === 'playing';
        const drawEase = 1 - Math.pow(1 - state.drawPower, 2);
        const effYaw = state.yaw + state.swayX;
        const effPitch = state.pitch + state.swayY + state.recoilKick;
        _euler.set(effPitch, effYaw, 0, 'YXZ');
        _q1.setFromEuler(_euler);

        state.camPos.lerp(SHOOTER_EYE, 1 - Math.exp(-11 * dt));
        camera.position.copy(state.camPos);
        camera.quaternion.slerp(_q1, 1 - Math.exp(-14 * dt));

        // Frame first-person bow cleanly to the lower-right foreground, drawing closer to sight axis
        const bowX = THREE.MathUtils.lerp(0.28, 0.18, drawEase);
        const bowY = THREE.MathUtils.lerp(-0.22, -0.14, drawEase);
        const bowZ = THREE.MathUtils.lerp(-0.68, -0.74, drawEase) + state.recoilKick * 0.45;
        bowRig.root.scale.setScalar(0.92);
        bowRig.root.position.set(bowX, bowY, bowZ);
        bowRig.root.rotation.set(
          state.recoilKick * 1.4,
          THREE.MathUtils.lerp(0.08, 0.025, drawEase),
          THREE.MathUtils.lerp(0.14, 0.045, drawEase),
        );

        const twang = Math.sin(state.twangPhase) * state.twangAmp;
        const hasNocked = state.arrowsLeft > 0 && !state.pendingOutcome;
        bowRig.updatePose(drawEase, twang, hasNocked);

        const targetFov = state.isDrawing ? THREE.MathUtils.lerp(46, 35, drawEase) : 46;
        state.camFov = THREE.MathUtils.damp(state.camFov, targetFov, 8, dt);
      }

      if (Math.abs(camera.fov - state.camFov) > 0.02) {
        camera.fov = state.camFov;
        camera.updateProjectionMatrix();
      }

      renderer.render(scene, camera);

      // Throttled HUD readout refresh (~20 Hz) for smooth crisp telemetry without churn
      state.hudSyncAccum += dt;
      if (state.hudSyncAccum >= 0.05) {
        state.hudSyncAccum = 0;
        syncHudNow();
      }

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = window.requestAnimationFrame(tick);
      }
    };

    if (isSoftwareGl) {
      frameId = window.setTimeout(tick, 0);
    } else {
      frameId = window.requestAnimationFrame(tick);
    }

    return () => {
      disposed = true;
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      if (feedbackTimerRef.current !== null) {
        window.clearTimeout(feedbackTimerRef.current);
      }
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('contextmenu', onContextMenu);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onWindowBlur);
      window.removeEventListener('resize', onResize);
      dom.removeEventListener('webglcontextlost', onContextLost);
      dom.removeEventListener('webglcontextrestored', onContextRestored);

      clearRoundObjects();
      for (const item of envDisposables) item.dispose();
      bowRig.dispose();
      arrowGeo.dispose();
      previewGeo.dispose();
      previewMat.dispose();
      particleGeo.dispose();
      particleMat.dispose();
      moteGeo.dispose();
      moteMat.dispose();
      mats.dispose();
      textures.dispose();
      envRT.dispose();
      audio.dispose();
      renderer.dispose();
      if (dom.parentNode === mount) {
        mount.removeChild(dom);
      }
    };
  }, [pushFeedback]);

  const windAngleDeg = (Math.atan2(hud.windZ, hud.windX) * 180) / Math.PI;
  const accuracyPct =
    hud.shotsFired > 0 ? Math.round((hud.shotsLanded / hud.shotsFired) * 100) : 0;
  const remainingTargets = Math.max(0, hud.targetsTotal - hud.targetsHit);

  // SVG curved tension meter arc hugging lower rim of central reticle
  const arcRadius = 30;
  const arcHalfCircum = Math.PI * arcRadius * 0.76;
  const arcOffset = arcHalfCircum * (1 - hud.drawPower);
  const reticleScale = hud.isDrawing ? 1 - hud.drawPower * 0.42 : 1;

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#16221d]">
      {/* Dedicated empty mount node for stable Three.js WebGL lifecycle */}
      <div
        ref={canvasMountRef}
        className={`h-full w-full ${hud.phase === 'playing' ? 'cursor-crosshair' : 'cursor-default'}`}
      />

      {/* Graceful fallback if WebGL is unavailable or context lost */}
      {webglError && (
        <div className="absolute inset-0 z-40 flex items-center justify-center bg-[#16221d] p-6">
          <div className="max-w-md border border-[#f5f2e8]/15 bg-[#101815] p-8 text-center">
            <h1 className="font-display text-2xl font-medium text-[#f5f2e8]">Val d’Or</h1>
            <p className="mt-3 text-sm leading-relaxed text-[#f5f2e8]/75">{webglError}</p>
          </div>
        </div>
      )}

      {/* START / TITLE SCREEN OVERLAY */}
      {hud.phase === 'title' && !webglError && (
        <div className="pointer-events-none absolute inset-0 z-20 flex flex-col justify-between bg-gradient-to-t from-[#0d1511]/82 via-[#0d1511]/18 to-[#0d1511]/30 p-6 sm:p-12">
          <div className="flex items-center justify-between gap-8 text-sm text-[#f5f2e8]/88">
            <span className="font-display text-lg font-medium tracking-tight whitespace-nowrap shrink-0">
              Val d’Or
            </span>
            <div className="flex items-center gap-3 text-xs text-[#f5f2e8]/80 tabular-figures">
              {hud.lastRunScore !== null && (
                <>
                  <span>Dernière partie {hud.lastRunScore.toLocaleString('fr-FR')} pts</span>
                  <span aria-hidden="true">·</span>
                </>
              )}
              <span>
                Record{' '}
                <strong className="font-mono font-medium text-[#f2c861]">
                  {hud.bestScore.toLocaleString('fr-FR')}
                </strong>{' '}
                pts
              </span>
            </div>
          </div>

          <div className="pointer-events-auto max-w-xl pb-4 sm:pb-6">
            <p className="text-sm text-[#f2ead7]/82">Tir à l’arc de plein air</p>
            <h1
              className="mt-2 font-display text-5xl font-medium tracking-tight text-[#f8f5ec] sm:text-6xl"
              style={{ textWrap: 'balance' }}
            >
              Val d’Or
            </h1>
            <p className="mt-4 max-w-md text-sm leading-relaxed text-[#f5f2e8]/82 sm:text-base">
              Lisez le vent dans les fanions, compensez la gravité et validez chaque cible pour
              accéder aux manches suivantes.
            </p>
            <div className="mt-7 flex items-center gap-6">
              <button
                type="button"
                onClick={() => actionsRef.current?.startGame()}
                className="min-h-[44px] cursor-pointer rounded-md bg-[#dfb043] px-8 py-3 text-sm font-semibold text-[#131a16] transition-colors duration-150 hover:bg-[#e9bf5c] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#f5f2e8] whitespace-nowrap shrink-0"
              >
                Jouer
              </button>
              <span className="text-xs text-[#f5f2e8]/74">
                Souris pour viser · Maintenir le clic pour bander · Relâcher pour tirer
              </span>
            </div>
          </div>
        </div>
      )}

      {/* ACTIVE GAMEPLAY HUD */}
      {hud.phase === 'playing' && !webglError && (
        <>
          {/* Unobtrusive top gradient strip with unboxed tabular telemetry */}
          <header className="pointer-events-none absolute inset-x-0 top-0 z-20 bg-gradient-to-b from-[#0d1511]/78 via-[#0d1511]/34 to-transparent px-5 pt-4 pb-9 sm:px-8">
            <div className="mx-auto flex max-w-6xl items-center justify-between gap-4">
              {/* Zone 1: Brand & Round progress */}
              <div className="flex items-baseline gap-2.5 text-sm text-[#f6f3ea] min-w-0">
                <span className="font-display text-lg font-medium tracking-tight whitespace-nowrap shrink-0">
                  Val d’Or
                </span>
                <span className="text-[#f6f3ea]/40" aria-hidden="true">
                  ·
                </span>
                <span className="tabular-figures whitespace-nowrap shrink-0 text-[#f6f3ea]/92">
                  Manche <strong className="font-mono font-semibold">{hud.round}</strong>
                </span>
                <span className="hidden text-[#f6f3ea]/40 md:inline" aria-hidden="true">
                  ·
                </span>
                <span className="hidden truncate text-[#f6f3ea]/76 md:inline">{hud.roundTitle}</span>
                <span className="text-[#f6f3ea]/40" aria-hidden="true">
                  ·
                </span>
                <span className="tabular-figures whitespace-nowrap shrink-0 text-[#f6f3ea]/92">
                  Cibles{' '}
                  <strong className="font-mono font-semibold text-[#f3ca65]">
                    {hud.targetsHit}/{hud.targetsTotal}
                  </strong>
                </span>
              </div>

              {/* Zone 2: Live wind compass indicator */}
              <div
                className="flex items-center gap-2.5 text-xs text-[#f6f3ea] shrink-0"
                aria-label={`Vent ${hud.windSpeed.toFixed(1)} mètres par seconde, ${hud.windLabel}`}
              >
                <svg
                  width="30"
                  height="30"
                  viewBox="0 0 32 32"
                  className="shrink-0"
                  aria-hidden="true"
                >
                  <circle
                    cx="16"
                    cy="16"
                    r="13.5"
                    fill="rgba(14, 21, 17, 0.58)"
                    stroke="rgba(246, 243, 234, 0.36)"
                    strokeWidth="1.2"
                  />
                  <g
                    style={{
                      transform: `rotate(${windAngleDeg}deg)`,
                      transformOrigin: '16px 16px',
                      transition: 'transform 120ms linear',
                    }}
                  >
                    <line
                      x1="8"
                      y1="16"
                      x2="22"
                      y2="16"
                      stroke="#f3ca65"
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                    <polygon points="25,16 19.2,12.2 20.6,16 19.2,19.8" fill="#f3ca65" />
                  </g>
                </svg>
                <div className="leading-tight">
                  <div className="font-mono text-sm font-medium tabular-figures text-[#f8f5ec] whitespace-nowrap">
                    {hud.windSpeed.toFixed(1).replace('.', ',')} m/s
                  </div>
                  <div className="hidden text-[11px] text-[#f6f3ea]/74 sm:block whitespace-nowrap">
                    {hud.windLabel}
                  </div>
                </div>
              </div>

              {/* Zone 3: Quiver count & Score */}
              <div className="flex items-center gap-3 text-sm text-[#f6f3ea] shrink-0 tabular-figures">
                <div className="flex items-center gap-2 whitespace-nowrap">
                  <span className="hidden text-[#f6f3ea]/76 sm:inline">Flèches</span>
                  <span
                    className={`font-mono font-semibold ${
                      hud.arrowsLeft <= 1 ? 'text-[#f59c6c]' : 'text-[#f8f5ec]'
                    }`}
                  >
                    {hud.arrowsLeft}
                  </span>
                  <div className="hidden items-center gap-1 lg:flex" aria-hidden="true">
                    {Array.from({ length: hud.arrowsTotal }).map((_, i) => (
                      <span
                        key={i}
                        className={`block h-3.5 w-[2px] ${
                          i < hud.arrowsLeft ? 'bg-[#f3ca65]' : 'bg-[#f6f3ea]/22'
                        }`}
                      />
                    ))}
                  </div>
                </div>
                <span className="text-[#f6f3ea]/40" aria-hidden="true">
                  ·
                </span>
                <div className="whitespace-nowrap">
                  <span className="hidden text-[#f6f3ea]/76 sm:inline">Score </span>
                  <strong className="font-mono font-semibold text-[#f8f5ec]">
                    {hud.score.toLocaleString('fr-FR')}
                  </strong>
                </div>
              </div>
            </div>
          </header>

          {/* Transient precision shot feedback */}
          {feedback && (
            <div
              key={feedback.id}
              className="pointer-events-none absolute left-1/2 top-20 z-20 -translate-x-1/2 text-center"
              role="status"
              aria-live="polite"
            >
              <div className="rounded-md border border-[#f5f2e8]/16 bg-[#101815]/82 px-5 py-2">
                <div className="flex items-baseline justify-center gap-2.5 whitespace-nowrap">
                  <span
                    className={`font-display text-lg font-medium ${
                      feedback.tone === 'gold'
                        ? 'text-[#f3ca65]'
                        : feedback.tone === 'miss'
                          ? 'text-[#f2a18f]'
                          : 'text-[#f8f5ec]'
                    }`}
                  >
                    {feedback.label}
                  </span>
                  {feedback.points > 0 && (
                    <span className="font-mono text-sm font-semibold tabular-figures text-[#f3ca65]">
                      +{feedback.points}
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-xs text-[#f5f2e8]/74 tabular-figures whitespace-nowrap">
                  {feedback.detail}
                </div>
              </div>
            </div>
          )}

          {/* Minimal central aiming reticle + curved tension gauge */}
          {!hud.inFlight && hud.arrowsLeft > 0 && (
            <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center">
              <svg width="84" height="84" viewBox="0 0 84 84" aria-hidden="true">
                <g
                  style={{
                    transform: `scale(${reticleScale})`,
                    transformOrigin: '42px 42px',
                    transition: 'transform 60ms linear',
                  }}
                >
                  <circle
                    cx="42"
                    cy="42"
                    r="18"
                    fill="none"
                    stroke="rgba(248, 245, 236, 0.72)"
                    strokeWidth="1.25"
                  />
                  <line x1="42" y1="19" x2="42" y2="25" stroke="rgba(248, 245, 236, 0.75)" strokeWidth="1.2" />
                  <line x1="42" y1="59" x2="42" y2="65" stroke="rgba(248, 245, 236, 0.75)" strokeWidth="1.2" />
                  <line x1="19" y1="42" x2="25" y2="42" stroke="rgba(248, 245, 236, 0.75)" strokeWidth="1.2" />
                  <line x1="59" y1="42" x2="65" y2="42" stroke="rgba(248, 245, 236, 0.75)" strokeWidth="1.2" />
                </g>
                <circle
                  cx="42"
                  cy="42"
                  r="2.1"
                  fill={hud.drawPower >= 0.9 ? '#f3ca65' : '#f8f5ec'}
                />
                {hud.isDrawing && (
                  <>
                    <circle
                      cx="42"
                      cy="42"
                      r={arcRadius}
                      fill="none"
                      stroke="rgba(14, 21, 17, 0.55)"
                      strokeWidth="3.2"
                      strokeDasharray={`${arcHalfCircum} 220`}
                      strokeLinecap="round"
                      transform="rotate(22 42 42)"
                    />
                    <circle
                      cx="42"
                      cy="42"
                      r={arcRadius}
                      fill="none"
                      stroke={hud.fatigue > 0.55 ? '#ea8a65' : '#f3ca65'}
                      strokeWidth="2.6"
                      strokeDasharray={`${arcHalfCircum} 220`}
                      strokeDashoffset={arcOffset}
                      strokeLinecap="round"
                      transform="rotate(22 42 42)"
                    />
                  </>
                )}
              </svg>
            </div>
          )}

          {/* Unified collapsible bottom control dock (solid translucent matte surface, zero backdrop-blur) */}
          <div className="pointer-events-none absolute inset-x-0 bottom-4 z-20 flex flex-col items-center px-3">
            <button
              type="button"
              onClick={() => setDockCollapsed((c) => !c)}
              aria-expanded={!dockCollapsed}
              className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 rounded-md border border-[#f5f2e8]/16 bg-[#101815]/84 px-3 py-1 text-[11px] font-medium text-[#f5f2e8]/84 transition-colors duration-150 hover:text-[#f8f5ec] focus-visible:outline-2 focus-visible:outline-[#f3ca65] whitespace-nowrap shrink-0 cursor-pointer"
            >
              {dockCollapsed ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              <span>{dockCollapsed ? 'Afficher' : 'Masquer'}</span>
            </button>

            <div
              className="motion-safe-only pointer-events-auto flex max-w-[94vw] items-center gap-3 rounded-lg border border-[#f5f2e8]/16 bg-[#101815]/86 px-4 py-2 text-xs text-[#f5f2e8] transition-transform duration-200 sm:gap-5"
              style={{
                transform: dockCollapsed ? 'translateY(calc(100% + 28px))' : 'translateY(0)',
                pointerEvents: dockCollapsed ? 'none' : 'auto',
              }}
            >
              {/* Live elevation / azimuth / draw power */}
              <div className="flex items-center gap-3 font-mono tabular-figures text-[#f5f2e8]/90 sm:gap-4">
                <div className="whitespace-nowrap">
                  <span className="font-sans text-[#f5f2e8]/60">Élév. </span>
                  <span>
                    {hud.elevationDeg >= 0 ? '+' : ''}
                    {hud.elevationDeg.toFixed(1)}°
                  </span>
                </div>
                <div className="hidden whitespace-nowrap sm:block">
                  <span className="font-sans text-[#f5f2e8]/60">Azim. </span>
                  <span>
                    {hud.azimuthDeg >= 0 ? '+' : ''}
                    {hud.azimuthDeg.toFixed(1)}°
                  </span>
                </div>
                <div className="flex items-center gap-2 whitespace-nowrap">
                  <span className="font-sans text-[#f5f2e8]/60">Force</span>
                  <div className="h-1.5 w-14 overflow-hidden bg-[#f5f2e8]/16 sm:w-20">
                    <div
                      className="h-full origin-left bg-[#e6ba4f]"
                      style={{ transform: `scaleX(${hud.drawPower})` }}
                    />
                  </div>
                  <span className="w-8 text-right">{Math.round(hud.drawPower * 100)}%</span>
                </div>
              </div>

              <div className="h-4 w-px bg-[#f5f2e8]/16 shrink-0" aria-hidden="true" />

              {/* Functional controls */}
              <div className="flex items-center gap-1 sm:gap-1.5">
                <button
                  type="button"
                  onClick={() => actionsRef.current?.toggleGuide()}
                  aria-pressed={hud.guideEnabled}
                  title="Afficher ou masquer l’aperçu de trajectoire (G)"
                  className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded px-2.5 py-1.5 font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#f3ca65] ${
                    hud.guideEnabled
                      ? 'bg-[#f5f2e8]/14 text-[#f8f5ec]'
                      : 'text-[#f5f2e8]/66 hover:text-[#f8f5ec]'
                  }`}
                >
                  {hud.guideEnabled ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                  <span className="hidden sm:inline">Guide</span>
                </button>

                <button
                  type="button"
                  onClick={() => actionsRef.current?.toggleFollowCam()}
                  aria-pressed={hud.followCam}
                  title="Basculer le suivi caméra de la flèche (C)"
                  className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded px-2.5 py-1.5 font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#f3ca65] ${
                    hud.followCam
                      ? 'bg-[#f5f2e8]/14 text-[#f8f5ec]'
                      : 'text-[#f5f2e8]/66 hover:text-[#f8f5ec]'
                  }`}
                >
                  {hud.followCam ? <Video className="h-3.5 w-3.5" /> : <VideoOff className="h-3.5 w-3.5" />}
                  <span className="hidden sm:inline">{hud.followCam ? 'Suivi' : 'Fixe'}</span>
                </button>

                <button
                  type="button"
                  onClick={() => actionsRef.current?.toggleMute()}
                  aria-pressed={hud.muted}
                  title="Activer ou couper le son (M)"
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded px-2.5 py-1.5 font-medium text-[#f5f2e8]/76 transition-colors duration-150 hover:text-[#f8f5ec] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#f3ca65]"
                >
                  {hud.muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                  <span className="sr-only">Son</span>
                </button>

                <button
                  type="button"
                  onClick={() => actionsRef.current?.restartRound()}
                  title="Recommencer la manche (R)"
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded px-2.5 py-1.5 font-medium text-[#f5f2e8]/76 transition-colors duration-150 hover:text-[#f8f5ec] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#f3ca65]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span className="sr-only">Recommencer</span>
                </button>

                <button
                  type="button"
                  onClick={() => actionsRef.current?.returnToTitle()}
                  title="Retour à l’écran d’accueil"
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded px-2.5 py-1.5 font-medium text-[#f5f2e8]/76 transition-colors duration-150 hover:text-[#f8f5ec] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#f3ca65]"
                >
                  <Home className="h-3.5 w-3.5" />
                  <span className="hidden md:inline">Accueil</span>
                </button>
              </div>
            </div>
          </div>
        </>
      )}

      {/* ROUND CLEARED OVERLAY */}
      {hud.phase === 'round_clear' && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#0d1511]/58 p-6">
          <div className="w-full max-w-md rounded-lg border border-[#f5f2e8]/18 bg-[#101815]/94 p-8">
            <p className="text-xs text-[#f3ca65]">
              Manche {hud.round} · {hud.roundTitle}
            </p>
            <h2 className="mt-1.5 font-display text-3xl font-medium text-[#f8f5ec]">
              Toutes les cibles validées
            </h2>

            <dl className="mt-6 divide-y divide-[#f5f2e8]/12 border-y border-[#f5f2e8]/12 text-sm">
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Flèches restantes ({hud.arrowsLeft})</dt>
                <dd className="font-mono font-medium tabular-figures text-[#f3ca65]">
                  +{hud.roundBonus.toLocaleString('fr-FR')} pts
                </dd>
              </div>
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Score total</dt>
                <dd className="font-mono font-semibold tabular-figures text-[#f8f5ec]">
                  {hud.score.toLocaleString('fr-FR')} pts
                </dd>
              </div>
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Étape suivante</dt>
                <dd className="text-[#f5f2e8]/92">
                  Manche {hud.round + 1} · {hud.nextRoundTitle}
                </dd>
              </div>
            </dl>

            <div className="mt-7 flex items-center justify-between gap-4">
              <button
                type="button"
                onClick={() => actionsRef.current?.returnToTitle()}
                className="min-h-[42px] cursor-pointer px-2 py-2 text-sm text-[#f5f2e8]/74 transition-colors hover:text-[#f8f5ec] whitespace-nowrap shrink-0"
              >
                Accueil
              </button>
              <button
                type="button"
                onClick={() => actionsRef.current?.nextRound()}
                className="min-h-[44px] cursor-pointer rounded-md bg-[#dfb043] px-6 py-2.5 text-sm font-semibold text-[#131a16] transition-colors hover:bg-[#e9bf5c] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#f5f2e8] whitespace-nowrap shrink-0"
              >
                Manche suivante
              </button>
            </div>
          </div>
        </div>
      )}

      {/* GAME OVER OVERLAY */}
      {hud.phase === 'game_over' && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#0d1511]/62 p-6">
          <div className="w-full max-w-md rounded-lg border border-[#f5f2e8]/18 bg-[#101815]/94 p-8">
            <p className="text-xs text-[#f2a18f]">
              {remainingTargets === 1
                ? '1 cible restante sans flèche'
                : `${remainingTargets} cibles restantes sans flèche`}
            </p>
            <h2 className="mt-1.5 font-display text-3xl font-medium text-[#f8f5ec]">
              Partie terminée
            </h2>

            <dl className="mt-6 divide-y divide-[#f5f2e8]/12 border-y border-[#f5f2e8]/12 text-sm">
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Score final</dt>
                <dd className="font-mono font-semibold tabular-figures text-[#f8f5ec]">
                  {hud.score.toLocaleString('fr-FR')} pts
                </dd>
              </div>
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Manche atteinte</dt>
                <dd className="font-mono tabular-figures text-[#f5f2e8]/92">
                  Manche {hud.round} · {hud.targetsHit}/{hud.targetsTotal}
                </dd>
              </div>
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Précision</dt>
                <dd className="font-mono tabular-figures text-[#f5f2e8]/92">
                  {accuracyPct} % ({hud.shotsLanded}/{hud.shotsFired})
                </dd>
              </div>
              <div className="flex items-center justify-between py-3">
                <dt className="text-[#f5f2e8]/72">Meilleur score</dt>
                <dd className="font-mono font-medium tabular-figures text-[#f3ca65]">
                  {hud.bestScore.toLocaleString('fr-FR')} pts
                </dd>
              </div>
            </dl>

            <div className="mt-7 flex items-center justify-between gap-4">
              <button
                type="button"
                onClick={() => actionsRef.current?.startGame()}
                className="min-h-[42px] cursor-pointer rounded-md border border-[#f5f2e8]/20 px-4 py-2 text-sm font-medium text-[#f5f2e8] transition-colors hover:bg-[#f5f2e8]/10 whitespace-nowrap shrink-0"
              >
                Rejouer
              </button>
              <button
                type="button"
                onClick={() => actionsRef.current?.returnToTitle()}
                className="min-h-[44px] cursor-pointer rounded-md bg-[#dfb043] px-6 py-2.5 text-sm font-semibold text-[#131a16] transition-colors hover:bg-[#e9bf5c] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#f5f2e8] whitespace-nowrap shrink-0"
              >
                Écran d’accueil
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
