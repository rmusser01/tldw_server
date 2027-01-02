import dynamic from 'next/dynamic'
import { withPageTitle } from '@web/components/navigation/withPageTitle'

const Rpg = dynamic(() => import('@/routes/option-rpg'), { ssr: false })

export default withPageTitle('RPG', Rpg)
