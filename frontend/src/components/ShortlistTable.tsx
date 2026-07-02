import { Table, Text } from '@mantine/core'
import type { CandidateResult } from '../types'
import { VerdictBadge } from './VerdictBadge'

interface ShortlistTableProps {
  candidates: CandidateResult[]
}

export function ShortlistTable({ candidates }: ShortlistTableProps) {
  const ranked = [...candidates]
    .filter((c) => c.rank != null)
    .sort((a, b) => (a.rank ?? 999) - (b.rank ?? 999))

  if (ranked.length < 2) return null

  return (
    <Table withTableBorder withColumnBorders highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Rank</Table.Th>
          <Table.Th>Candidate</Table.Th>
          <Table.Th>Score</Table.Th>
          <Table.Th>Verdict</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {ranked.map((c) => (
          <Table.Tr key={c.id}>
            <Table.Td>#{c.rank}</Table.Td>
            <Table.Td>{c.name ?? c.filename}</Table.Td>
            <Table.Td>
              <Text fw={700}>{c.final_score?.toFixed(1) ?? '—'}</Text>
            </Table.Td>
            <Table.Td>
              <VerdictBadge verdict={c.verdict} />
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  )
}
