// Small outline icon set (24px grid, 1.8 stroke) so the UI has no icon-library dependency.
import type { ReactNode } from "react";

const Svg = ({ children, size = 20 }: { children: ReactNode; size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {children}
  </svg>
);

export const IconHome = () => (
  <Svg><path d="M4 11l8-7 8 7" /><path d="M6 10v9h12v-9" /></Svg>
);
export const IconQueue = () => (
  <Svg><path d="M8 6h12M8 12h12M8 18h12" /><circle cx="4" cy="6" r="1" /><circle cx="4" cy="12" r="1" /><circle cx="4" cy="18" r="1" /></Svg>
);
export const IconGrid = () => (
  <Svg><rect x="4" y="4" width="6" height="6" rx="1" /><rect x="14" y="4" width="6" height="6" rx="1" /><rect x="4" y="14" width="6" height="6" rx="1" /><rect x="14" y="14" width="6" height="6" rx="1" /></Svg>
);
export const IconLog = () => (
  <Svg><path d="M7 4h10a1 1 0 011 1v15l-6-3-6 3V5a1 1 0 011-1z" /></Svg>
);
export const IconBook = () => (
  <Svg><path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2V5z" /><path d="M4 19a2 2 0 012-2h13" /></Svg>
);
export const IconSpark = ({ size = 18 }: { size?: number }) => (
  <Svg size={size}><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="M19 16l.7 1.8 1.8.7-1.8.7L19 21l-.7-1.8-1.8-.7 1.8-.7z" /></Svg>
);
export const IconClose = () => (
  <Svg size={18}><path d="M6 6l12 12M18 6L6 18" /></Svg>
);
export const IconArrow = () => (
  <Svg size={16}><path d="M5 12h14M13 6l6 6-6 6" /></Svg>
);
// status glyphs (paired with labels; never colour alone)
export const IconAlert = () => (
  <Svg size={13}><path d="M12 3l9 16H3z" /><path d="M12 10v4M12 17h.01" /></Svg>
);
export const IconUp = () => (
  <Svg size={13}><path d="M12 19V5M6 11l6-6 6 6" /></Svg>
);
export const IconEye = () => (
  <Svg size={13}><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></Svg>
);
export const IconCheck = () => (
  <Svg size={13}><path d="M5 12l5 5 9-10" /></Svg>
);
export const IconMic = ({ size = 20 }: { size?: number }) => (
  <Svg size={size}><rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" /></Svg>
);
export const IconSpeaker = ({ size = 20 }: { size?: number }) => (
  <Svg size={size}><path d="M4 10v4h4l5 4V6L8 10H4z" /><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12" /></Svg>
);
