import { useEffect, useRef, useState } from 'react'

import { uploadDocument } from '../api'
import type { UploadResponse } from '../api'

interface Props {
  onUploaded: (result: UploadResponse) => void
  onError: (message: string) => void
  /** Cosmetic role gate (Epic M / T3): when true, the controls are disabled for a
   *  role that cannot upload. Defaults to false so the component is unchanged
   *  when rendered without an auth context. */
  disabled?: boolean
}

/**
 * The page's focal upload card: a spacious drag-&-drop zone with an outlined
 * "Choose File" control on the left and a primary Submit button on the right.
 *
 * Selecting (or dropping) a file shows its name and a local browser preview so
 * the reviewer sees the document before anything is sent. Submit POSTs to
 * /api/ingest/upload and hands the resulting metadata up to the parent.
 */
export default function FileUploader({ onUploaded, onError, disabled = false }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [localUrl, setLocalUrl] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  // Revoke the object URL when it changes or the component unmounts.
  useEffect(() => {
    return () => {
      if (localUrl) URL.revokeObjectURL(localUrl)
    }
  }, [localUrl])

  function selectFile(chosen: File | null) {
    if (localUrl) URL.revokeObjectURL(localUrl)
    setFile(chosen)
    setLocalUrl(chosen ? URL.createObjectURL(chosen) : null)
    onError('')
  }

  function handleChoose(e: React.ChangeEvent<HTMLInputElement>) {
    selectFile(e.target.files?.[0] ?? null)
  }

  function clearFile() {
    selectFile(null)
    // Reset the native input so re-picking the same file still fires onChange.
    if (inputRef.current) inputRef.current.value = ''
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault()
    setDragging(false)
    selectFile(e.dataTransfer.files?.[0] ?? null)
  }

  async function handleSubmit() {
    if (!file) return
    setUploading(true)
    onError('')
    try {
      const result = await uploadDocument(file)
      onUploaded(result)
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  const isPdf = !!file && (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf'))

  return (
    <section className="uploader fade-in">
      <div
        className={`dropzone${dragging ? ' dropzone--drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <div className="dropzone-main">
          <span className="dropzone-icon" aria-hidden="true">
            <i className="bi bi-cloud-arrow-up" />
          </span>
          <div className="dropzone-copy">
            <h2 className="dropzone-title">Drag &amp; Drop your PDF here</h2>
            <div className="dropzone-actions">
              <input
                ref={inputRef}
                id="file-input"
                type="file"
                accept="application/pdf,.pdf"
                onChange={handleChoose}
                hidden
              />
              <button
                type="button"
                className="btn btn-outline"
                onClick={() => inputRef.current?.click()}
                disabled={disabled}
              >
                <i className="bi bi-folder2-open" aria-hidden="true" /> Choose File
              </button>
              {file && (
                <span className="filename-chip">
                  <span className="filename">{file.name}</span>
                  <button
                    type="button"
                    className="filename-clear"
                    aria-label="Remove selected file"
                    title="Remove file"
                    onClick={clearFile}
                  >
                    <i className="bi bi-x-lg" aria-hidden="true" />
                  </button>
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="dropzone-submit">
          <button
            type="button"
            className="btn btn-primary btn-lg"
            onClick={handleSubmit}
            disabled={disabled || !file || uploading}
          >
            {uploading ? 'Uploading…' : 'Upload'}
          </button>
          {uploading && <span className="spinner" aria-label="Uploading" />}
        </div>
      </div>

      {localUrl && (
        <div className="local-preview">
          <h3>Local preview (before upload)</h3>
          {isPdf ? (
            <embed src={localUrl} type="application/pdf" className="pdf-embed" />
          ) : (
            <p className="notice">Selected file is not a PDF; the backend preview may be limited.</p>
          )}
        </div>
      )}
    </section>
  )
}
