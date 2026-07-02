import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Alert,
  Button,
  Container,
  Divider,
  Group,
  Loader,
  Stack,
  Tabs,
  Text,
  Title,
} from '@mantine/core'
import { notifications } from '@mantine/notifications'
import { IconAlertCircle, IconCheck } from '@tabler/icons-react'
import { createRun, getRun, listRuns } from './api/runs'
import { JDInput } from './components/JDInput'
import { ResumeUploader } from './components/ResumeUploader'
import { ResultsView } from './components/ResultsView'
import { RunHistoryTable } from './components/RunHistoryTable'
import type { RunResponse, RunSummary } from './types'

type SubmitState = 'idle' | 'submitting' | 'polling' | 'done' | 'error'

export default function App() {
  const [activeTab, setActiveTab] = useState<string>('new')

  // Form state
  const [jdText, setJdText] = useState('')
  const [jdFile, setJdFile] = useState<File | null>(null)
  const [resumeFiles, setResumeFiles] = useState<File[]>([])

  // Run state
  const [submitState, setSubmitState] = useState<SubmitState>('idle')
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [currentRun, setCurrentRun] = useState<RunResponse | null>(null)
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  // History tab
  const [history, setHistory] = useState<RunSummary[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)

  const stopPoll = useCallback(() => {
    if (pollTimer.current) {
      clearTimeout(pollTimer.current)
      pollTimer.current = null
    }
  }, [])

  useEffect(() => () => stopPoll(), [stopPoll])

  const pollRun = useCallback(
    (runId: string) => {
      pollTimer.current = setTimeout(async () => {
        try {
          const run = await getRun(runId)
          setCurrentRun(run)
          if (run.status === 'completed') {
            setSubmitState('done')
            notifications.show({
              title: 'Scoring complete',
              message: `Run ${runId.slice(0, 8)} finished.`,
              color: 'green',
              icon: <IconCheck size={16} />,
            })
          } else if (run.status === 'failed') {
            setSubmitState('error')
            setErrorMsg(run.error_message ?? 'Pipeline failed.')
          } else {
            pollRun(runId)
          }
        } catch {
          pollRun(runId)
        }
      }, 2000)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  )

  async function handleSubmit() {
    if (resumeFiles.length === 0) {
      notifications.show({ message: 'Please upload at least one resume.', color: 'red' })
      return
    }
    if (!jdText.trim() && !jdFile) {
      notifications.show({ message: 'Please provide a job description.', color: 'red' })
      return
    }

    setSubmitState('submitting')
    setErrorMsg(null)
    setCurrentRun(null)

    const fd = new FormData()
    if (jdText.trim()) fd.append('jd_text', jdText.trim())
    if (jdFile) fd.append('jd_file', jdFile)
    for (const f of resumeFiles) fd.append('resume_files', f)

    try {
      const run = await createRun(fd)
      setCurrentRun(run)
      setSubmitState('polling')
      pollRun(run.id)
    } catch (err) {
      setSubmitState('error')
      setErrorMsg(err instanceof Error ? err.message : 'Failed to create run.')
    }
  }

  function handleReset() {
    stopPoll()
    setSubmitState('idle')
    setErrorMsg(null)
    setCurrentRun(null)
    setJdText('')
    setJdFile(null)
    setResumeFiles([])
  }

  async function loadHistory() {
    setHistoryLoading(true)
    try {
      setHistory(await listRuns())
    } catch {
      notifications.show({ message: 'Failed to load run history.', color: 'red' })
    } finally {
      setHistoryLoading(false)
    }
  }

  async function handleHistorySelect(runId: string) {
    try {
      const run = await getRun(runId)
      setCurrentRun(run)
      setSubmitState('done')
      setActiveTab('new')
    } catch {
      notifications.show({ message: 'Failed to load run.', color: 'red' })
    }
  }

  function handleTabChange(tab: string | null) {
    if (!tab) return
    setActiveTab(tab)
    if (tab === 'history') loadHistory()
  }

  return (
    <Container size="lg" py="xl">
      <Title mb="xs">JD Screener Agent</Title>
      <Text c="dimmed" mb="lg" size="sm">
        Upload a job description and resumes to get a weighted match score, per-criterion
        breakdown, and ranked shortlist.
      </Text>

      <Tabs value={activeTab} onChange={handleTabChange}>
        <Tabs.List mb="lg">
          <Tabs.Tab value="new">New Run</Tabs.Tab>
          <Tabs.Tab value="history">History</Tabs.Tab>
        </Tabs.List>

        <Tabs.Panel value="new">
          {(submitState === 'idle' || submitState === 'submitting') && (
            <Stack gap="md">
              <Title order={4}>Job Description</Title>
              <JDInput onTextChange={setJdText} onFileChange={setJdFile} />

              <Divider />

              <Title order={4}>Resumes</Title>
              <ResumeUploader
                onFilesChange={setResumeFiles}
                candidateErrors={currentRun?.candidates.filter((c) => c.parse_error != null)}
              />

              <Group mt="sm">
                <Button
                  onClick={handleSubmit}
                  loading={submitState === 'submitting'}
                  disabled={submitState === 'submitting'}
                >
                  Run Screening
                </Button>
              </Group>
            </Stack>
          )}

          {submitState === 'polling' && (
            <Stack align="center" gap="md" py="xl">
              <Loader size="lg" />
              <Text c="dimmed">Scoring in progress…</Text>
            </Stack>
          )}

          {submitState === 'error' && (
            <Stack gap="md">
              <Alert
                color="red"
                icon={<IconAlertCircle size={16} />}
                title="Run failed"
              >
                {errorMsg}
              </Alert>
              <Button variant="outline" onClick={handleReset}>Start over</Button>
            </Stack>
          )}

          {submitState === 'done' && currentRun && (
            <Stack gap="md">
              <Group justify="space-between">
                <Title order={3}>Results</Title>
                <Button variant="outline" size="sm" onClick={handleReset}>New run</Button>
              </Group>
              <ResultsView run={currentRun} />
            </Stack>
          )}
        </Tabs.Panel>

        <Tabs.Panel value="history">
          {historyLoading ? (
            <Group justify="center" py="xl">
              <Loader />
            </Group>
          ) : (
            <RunHistoryTable runs={history} onSelect={handleHistorySelect} />
          )}
        </Tabs.Panel>
      </Tabs>
    </Container>
  )
}
