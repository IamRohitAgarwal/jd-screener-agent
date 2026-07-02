import { Accordion, Divider, Stack, Text, Title } from '@mantine/core'
import type { RunResponse } from '../types'
import { CandidateBreakdown } from './CandidateBreakdown'
import { ShortlistTable } from './ShortlistTable'
import { WeightsSummary } from './WeightsSummary'

interface ResultsViewProps {
  run: RunResponse
}

export function ResultsView({ run }: ResultsViewProps) {
  const candidates = run.candidates ?? []
  const weights = run.weights_json

  return (
    <Stack gap="lg">
      {weights && <WeightsSummary weights={weights} />}

      {candidates.length >= 2 && (
        <>
          <Title order={4}>Shortlist</Title>
          <ShortlistTable candidates={candidates} />
          <Divider />
        </>
      )}

      <Title order={4}>
        {candidates.length === 1 ? 'Candidate Result' : `All Candidates (${candidates.length})`}
      </Title>

      {candidates.length === 0 ? (
        <Text c="dimmed">No candidates were processed.</Text>
      ) : (
        <Accordion multiple variant="separated">
          {candidates.map((c) => (
            <CandidateBreakdown key={c.id} candidate={c} />
          ))}
        </Accordion>
      )}
    </Stack>
  )
}
