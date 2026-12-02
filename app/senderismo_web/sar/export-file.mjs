export async function exportSarFile(filename, mimeType, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: mimeType}))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
