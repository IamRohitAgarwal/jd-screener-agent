import { Accordion, Alert, Badge, Group, Stack, Table, Text } from '@mantine/core'
import { IconAlertTriangle } from '@tabler/icons-react'
import type { CandidateResult } from '../types'
import { VerdictBadge } from './VerdictBadge'

const CRITERION_LABELS: Record<string, string> = {
  primary_skills: 'Primary Skills',
  secondary_skills: 'Secondary Skills',
  certifications: 'Certifications',
  experience: 'Experience',
  job_stability: 'Job Stability',
  semantic_match: 'Semantic Match',
}

interface CandidateBreakdownProps {
  candidate: CandidateResult
}

export function CandidateBreakdown({ candidate }: CandidateBreakdownProps) {
  const label = candidate.name ?? candidate.filename
  const breakdown = candidate.breakdown_json

  return (
    <Accordion.Item value={candidate.id}>
      <Accordion.Control>
        <Group gap="sm" wrap="nowrap">
          {candidate.rank != null && (
            <Badge variant="outline" color="gray" size="lg" radius="sm" style={{ minWidth: 36 }}>
              #{candidate.rank}
            </Badge>
          )}
          <Text fw={500} size="sm" style={{ flex: 1 }}>
            {label}
          </Text>
          {candidate.final_score != null && (
            <Text fw={700} size="lg">{candidate.final_score.toFixed(1)}</Text>
          )}
          <VerdictBadge verdict={candidate.verdict} />
          {candidate.low_confidence && (
            <Badge color="orange" size="sm" variant="light">Low confidence</Badge>
          )}
        </Group>
      </Accordion.Control>

      <Accordion.Panel>
        {candidate.parse_error && !breakdown && (
          <Alert
            color="red"
            icon={<IconAlertTriangle size={16} />}
            title="Parse / scoring error"
          >
            {candidate.parse_error}
          </Alert>
        )}

        {breakdown && (
          <Table withTableBorder withColumnBorders striped>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Criterion</Table.Th>
                <Table.Th>Weight</Table.Th>
                <Table.Th>Sub-score</Table.Th>
                <Table.Th>Evidence</Table.Th>
                <Table.Th>Flags</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {breakdown.breakdown.map((row) => (
                <Table.Tr key={row.name}>
                  <Table.Td>
                    <Text size="sm" fw={500}>{CRITERION_LABELS[row.name] ?? row.name}</Text>
                  </Table.Td>
                  <Table.Td>
                    <Text size="sm">{(row.weight * 100).toFixed(0)}%</Text>
                  </Table.Td>
                  <Table.Td>
                    <Text
                      size="sm"
                      fw={700}
                      c={row.sub_score >= 75 ? 'green' : row.sub_score >= 50 ? 'yellow' : 'red'}
                    >
                      {row.sub_score.toFixed(1)}
                    </Text>
                  </Table.Td>
                  <Table.Td>
                    <Stack gap={2}>
                      {row.evidence.map((e, i) => (
                        <Text key={i} size="xs">{e}</Text>
                      ))}
                    </Stack>
                  </Table.Td>
                  <Table.Td>
                    <Stack gap={2}>
                      {row.flags.map((f, i) => (
                        <Text key={i} size="xs" c="red">{f}</Text>
                      ))}
                    </Stack>
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        )}
      </Accordion.Panel>
    </Accordion.Item>
  )
}
