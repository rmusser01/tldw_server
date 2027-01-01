import { useRouter } from 'next/router';
import { buildMediaPermalinkSearch } from '@/components/Review/mediaPermalink';
import { RouteRedirect } from '@web/components/navigation/RouteRedirect';

export default function MediaItemRedirectPage() {
  const router = useRouter();
  if (!router.isReady) return null;

  const { id } = router.query;
  const mediaId = typeof id === 'string' && /^\d+$/.test(id) ? id.replace(/^0+/, '') : null;
  return <RouteRedirect to={`/media${buildMediaPermalinkSearch('', mediaId)}`} preserveParams={false} />;
}
