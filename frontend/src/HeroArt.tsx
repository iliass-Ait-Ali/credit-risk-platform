/** A flat illustration of a modern house, used on the landing page. Pure SVG: no photo to license or load. */
export function HeroArt() {
  return (
    <svg
      className="hero-art"
      viewBox="0 0 690 520"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Illustration of a modern house with a garden"
    >
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#4d97f5" />
          <stop offset="0.6" stopColor="#a9d0fb" />
          <stop offset="1" stopColor="#e6f1ff" />
        </linearGradient>
        <radialGradient id="sun" cx="0.2" cy="0.18" r="0.5">
          <stop offset="0" stopColor="#fff7d6" stopOpacity="0.95" />
          <stop offset="1" stopColor="#fff7d6" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#27406e" />
          <stop offset="1" stopColor="#14213d" />
        </linearGradient>
        <linearGradient id="glow" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#ffe3a1" />
          <stop offset="1" stopColor="#f6b756" />
        </linearGradient>
        <linearGradient id="lawn" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#7fb069" />
          <stop offset="1" stopColor="#4e8a4a" />
        </linearGradient>
      </defs>

      <rect width="690" height="520" fill="url(#sky)" />
      <rect width="690" height="520" fill="url(#sun)" />
      <path d="M0 330 Q120 270 250 320 T520 300 T690 320 V380 H0Z" fill="#9cc7a6" opacity="0.65" />

      {/* house */}
      <g>
        <rect x="150" y="236" width="360" height="132" fill="#f3ede3" />
        <rect x="262" y="168" width="228" height="76" fill="#faf6ef" />
        <rect x="246" y="158" width="262" height="12" rx="2" fill="#2f3038" />
        <rect x="134" y="226" width="394" height="12" rx="2" fill="#2f3038" />
        <rect x="170" y="258" width="150" height="100" fill="url(#glass)" />
        <rect x="176" y="264" width="62" height="88" fill="url(#glow)" opacity="0.9" />
        <path d="M239 264v88M297 264v88" stroke="#0e1830" strokeWidth="3" />
        <rect x="350" y="262" width="26" height="106" fill="#b9854f" />
        <rect x="380" y="262" width="110" height="68" fill="url(#glass)" />
        <path d="M435 262v68" stroke="#0e1830" strokeWidth="3" />
        <rect x="288" y="186" width="170" height="40" fill="url(#glass)" />
        <rect x="294" y="192" width="56" height="28" fill="url(#glow)" opacity="0.85" />
        <rect x="140" y="366" width="380" height="9" fill="#d8d0c2" />
      </g>

      {/* ground and path */}
      <path d="M0 372 H690 V520 H0Z" fill="url(#lawn)" />
      <path d="M250 520 L300 384 H470 L560 520Z" fill="#e9e6df" />
      <path d="M268 470 H520M280 432 H505M292 400 H488" stroke="#cfcac0" strokeWidth="3" />

      {/* palms */}
      {[
        { x: 70, y: 380, h: 190, s: 1.1 },
        { x: 600, y: 392, h: 170, s: 1 },
      ].map((palm) => (
        <g key={palm.x} transform={`translate(${palm.x} ${palm.y})`}>
          <path
            d={`M0 0 Q${6 * palm.s} ${-palm.h / 2} ${-4 * palm.s} ${-palm.h}`}
            stroke="#7a5a3a"
            strokeWidth={9 * palm.s}
            fill="none"
            strokeLinecap="round"
          />
          {[-80, -40, 0, 40, 80, 120, -120].map((angle) => (
            <ellipse
              key={angle}
              cx={-4 * palm.s}
              cy={-palm.h}
              rx={46 * palm.s}
              ry={9 * palm.s}
              fill="#2f7d4f"
              transform={`rotate(${angle - 90} ${-4 * palm.s} ${-palm.h}) translate(${40 * palm.s} 0)`}
            />
          ))}
        </g>
      ))}

      {/* shrubs */}
      {[
        [185, 392, 34],
        [228, 398, 26],
        [520, 396, 32],
        [560, 404, 24],
        [330, 400, 20],
      ].map(([cx, cy, r]) => (
        <g key={`${cx}-${cy}`}>
          <circle cx={cx} cy={cy} r={r} fill="#2f6f45" />
          <circle cx={Number(cx) - r / 3} cy={Number(cy) - r / 3} r={r / 2} fill="#3c8a55" />
        </g>
      ))}
    </svg>
  );
}
