import { useState } from 'react'
import { Group, SegmentedControl, Stack, Text, Textarea } from '@mantine/core'
import { Dropzone, MIME_TYPES } from '@mantine/dropzone'
import { IconFile, IconUpload, IconX } from '@tabler/icons-react'

interface JDInputProps {
  onTextChange: (text: string) => void
  onFileChange: (file: File | null) => void
}

export function JDInput({ onTextChange, onFileChange }: JDInputProps) {
  const [mode, setMode] = useState<'text' | 'file'>('text')
  const [jdText, setJdText] = useState('')
  const [jdFile, setJdFile] = useState<File | null>(null)

  function handleModeChange(value: string) {
    const next = value as 'text' | 'file'
    setMode(next)
    if (next === 'text') {
      onFileChange(null)
      setJdFile(null)
    } else {
      onTextChange('')
      setJdText('')
    }
  }

  function handleTextChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setJdText(e.target.value)
    onTextChange(e.target.value)
  }

  function handleDrop(files: File[]) {
    const file = files[0]
    if (file) {
      setJdFile(file)
      onFileChange(file)
    }
  }

  return (
    <Stack gap="sm">
      <SegmentedControl
        value={mode}
        onChange={handleModeChange}
        data={[
          { label: 'Type JD', value: 'text' },
          { label: 'Upload JD (PDF / DOCX)', value: 'file' },
        ]}
      />

      {mode === 'text' ? (
        <Textarea
          placeholder="Paste the full job description here…"
          minRows={8}
          autosize
          value={jdText}
          onChange={handleTextChange}
        />
      ) : (
        <>
          <Dropzone
            onDrop={handleDrop}
            accept={[MIME_TYPES.pdf, MIME_TYPES.docx]}
            maxFiles={1}
            multiple={false}
          >
            <Group justify="center" gap="xl" p="xl" style={{ pointerEvents: 'none' }}>
              <Dropzone.Accept>
                <IconUpload size={40} color="var(--mantine-color-blue-6)" />
              </Dropzone.Accept>
              <Dropzone.Reject>
                <IconX size={40} color="var(--mantine-color-red-6)" />
              </Dropzone.Reject>
              <Dropzone.Idle>
                <IconFile size={40} color="var(--mantine-color-dimmed)" />
              </Dropzone.Idle>
              <Stack gap={4} style={{ pointerEvents: 'none' }}>
                <Text size="lg" fw={500}>Drop JD file here or click to select</Text>
                <Text size="sm" c="dimmed">PDF or DOCX, one file only</Text>
              </Stack>
            </Group>
          </Dropzone>

          {jdFile && (
            <Text size="sm" c="teal">Selected: {jdFile.name}</Text>
          )}
        </>
      )}
    </Stack>
  )
}
