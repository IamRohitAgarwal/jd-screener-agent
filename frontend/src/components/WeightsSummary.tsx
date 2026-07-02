import { Paper, Title, SimpleGrid, Stack, Text, Progress } from '@mantine/core'

const LABELS: Record<string, string> = {
  primary_skills: 'Primary Skills',
  secondary_skills: 'Secondary Skills',
  certifications: 'Certifications',
  experience: 'Experience',
  job_stability: 'Job Stability',
  semantic_match: 'Semantic Match',
}

const COLORS: Record<string, string> = {
  primary_skills: 'blue',
  secondary_skills: 'cyan',
  certifications: 'violet',
  experience: 'orange',
  job_stability: 'grape',
  semantic_match: 'teal',
}

interface WeightsSummaryProps {
  weights: Record<string, number>
}

export function WeightsSummary({ weights }: WeightsSummaryProps) {
  return (
    <Paper p="md" withBorder>
      <Title order={4} mb="sm">Agent-Decided Category Weights</Title>
      <SimpleGrid cols={{ base: 2, sm: 3 }} spacing="xs">
        {Object.entries(weights).map(([key, value]) => (
          <Stack key={key} gap={4}>
            <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
              {LABELS[key] ?? key}
            </Text>
            <Progress
              value={value * 100}
              color={COLORS[key] ?? 'gray'}
              size="sm"
              radius="xl"
            />
            <Text size="sm" fw={500}>{(value * 100).toFixed(0)}%</Text>
          </Stack>
        ))}
      </SimpleGrid>
    </Paper>
  )
}
