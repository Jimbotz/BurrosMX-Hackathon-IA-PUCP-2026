const android = () => globalThis.Capacitor?.getPlatform?.() === 'android'

export const exportMessages = {
  saved: 'Archivo guardado.',
  cancelled: 'Exportación cancelada.',
  dismissed: 'Menú de compartir cerrado.',
  shared: 'Archivo entregado al menú de compartir.',
  download: 'Descarga iniciada.'
}

export function canShareSarFile(filename, mimeType) {
  if (android()) return true
  return typeof globalThis.File === 'function' && !!globalThis.navigator?.share &&
    !!navigator.canShare?.({files: [new File(['{}'], filename, {type: mimeType})]})
}

export function exportSarFile(filename, mimeType, data, action = 'save') {
  return exportAppFile(filename, mimeType, JSON.stringify(data, null, 2), action)
}

export async function exportAppFile(filename, mimeType, contents, action = 'save') {
  if (android()) {
    const bridge = globalThis.Capacitor.Plugins?.SarFiles
    if (!bridge) throw new Error('El complemento de exportación de Android no está disponible.')
    return (await bridge.exportFile({filename, contents, action})).status
  }
  if (action === 'share') {
    try {
      await navigator.share({files: [new File([contents], filename, {type: mimeType})]})
      return 'shared'
    } catch (error) {
      if (error.name === 'AbortError') return 'cancelled'
      throw error
    }
  }
  const url = URL.createObjectURL(new Blob([contents], {type: mimeType}))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.append(link)
  try {
    link.click()
    return 'download'
  } finally {
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}
