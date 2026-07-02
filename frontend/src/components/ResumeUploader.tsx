import { useState } from 'react'
import { ActionIcon, Badge, Group, Paper, Stack, Text } from '@mantine/core'
import { Dropzone, MIME_TYPES } from '@mantine/dropzone'
import { IconFile, IconUpload, IconX } from '@tabler/icons-react'
import type { CandidateResult } from '../types'

interface ResumeUploaderProps {
  onFilesChange: (files: File[]) => void
  candidateErrors?: CandidateResult[]
}

export function ResumeUploader({ onFilesChange, candidateErrors }: ResumeUploaderProps) {
  const [files, setFiles] = useState<File[]>([])

  const errorByFile = new Map(
    (candidateErrors ?? []).map((c) => [c.filename, c.parse_error])
  )

  function handleDrop(dropped: File[]) {
    const next = [...files, ...dropped]
    setFiles(next)
    onFilesChange(next)
  }

  function removeFile(index: number) {
    const next = files.filter((_, i) => i !== index)
    setFiles(next)
    onFilesChange(next)
  }

  return (
    <Stack gap="sm">
      <Dropzone
        onDrop={handleDrop}
        accept={[MIME_TYPES.pdf, MIME_TYPES.docx]}
        multiple
      >
        <Group justify="center" gap="xl" p="xl" style={{ pointerEvents: 'none' }}>
          <Dropzone.Accept>
            <IconUpload size={40} color="var(--mantine-color-blue-6)" />
          </Dropzone.Accept>
          <Dropzone.Reject>
            <IconX size={40} color="var(--mantine-color-red-6)" />
          </Dropzone.Reject>
          <Dropzone.Idle>
            <IconUpload size={40} color="var(--mantine-color-dimmed)" />
          </Dropzone.Idle>
          <Stack gap={4} style={{ pointerEvents: 'none' }}>
            <Text size="lg" fw={500}>Drop resume files here or click to select</Text>
            <Text size="sm" c="dimmed">PDF or DOCX, multiple files supported</Text>
          </Stack>
        </Group>
      </Dropzone>

      {files.length > 0 && (
        <Stack gap="xs">
          {files.map((file, i) => {
            const err = errorByFile.get(file.name)
            return (
              <Paper key={`${file.name}-${i}`} p="xs" withBorder>
                <Group justify="space-between" wrap="nowrap">
                  <Group gap="xs" wrap="nowrap" style={{ flex: 1, minWidth: 0 }}>
                    <IconFile size={16} style={{ flexShrink: 0 }} />
                    <Text size="sm" truncate>{file.name}</Text>
                    {err && <Badge color="red" size="sm">Error</Badge>}
                  </Group>
                  <ActionIcon
                    variant="subtle"
                    color="gray"
                    size="sm"
                    onClick={() => removeFile(i)}
                    aria-label={`Remove ${file.name}`}
                  >
                    <IconX size={14} />
                  </ActionIcon>
                </Group>
                {err && (
                  <Text size="xs" c="red" mt={4}>{err}</Text>
                )}
              </Paper>
            )
          })}
        </Stack>
      )}
    </Stack>
  )
}
