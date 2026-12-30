// APNG has the same MIME type as PNG and animates independently of our
// sprite timer. Its animation control chunk must precede the first IDAT.
export function isStillPng(bytes: Uint8Array): boolean {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    bytes.length < 33 ||
    view.getUint32(0) !== 0x89504e47 ||
    view.getUint32(4) !== 0x0d0a1a0a ||
    view.getUint32(8) !== 13 ||
    view.getUint32(12) !== 0x49484452 // IHDR
  ) return false;
  for (let offset = 33; offset + 12 <= bytes.length;) {
    const size = view.getUint32(offset) + 12;
    if (offset + size > bytes.length) return false;
    const type = view.getUint32(offset + 4);
    if (type === 0x6163544c) return false; // acTL
    if (type === 0x49444154) return true; // IDAT
    offset += size;
  }
  return false;
}
