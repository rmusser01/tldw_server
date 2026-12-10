import { bgRequest } from '@/services/background-proxy';
import { requestScopeFields, type ServicePromptRequestScope } from './domains/service-prompts';

export const PERSONAL_COLLECTION_PAGE_SIZE = 25;
export type MemberDomain = 'notes.note' | 'media.item' | 'chat.conversation' | 'reading.bookmark';
export type CollectionMember = {
  id: string;
  source_type: string;
  title: string;
  created_at: string;
  target: { domain: MemberDomain; object: string } | null;
};
export type CollectionRecord = {
  v: 1;
  name: string;
  description: string;
  created_at: string;
  archived: boolean;
  members: CollectionMember[];
};
export type PersonalCollection = { id: string; revision: number; record: CollectionRecord };
type Page = { items: PersonalCollection[]; total: number };
const ROOT = '/api/v1/personal-collections';

export function listPersonalCollections(
  scope: ServicePromptRequestScope,
  offset: number,
  signal?: AbortSignal
) {
  return bgRequest<Page>({
    ...requestScopeFields(scope),
    method: 'GET',
    abortSignal: signal,
    path: `${ROOT}?limit=${PERSONAL_COLLECTION_PAGE_SIZE}&offset=${offset}`,
  });
}

export function getPersonalCollection(scope: ServicePromptRequestScope, id: string) {
  return bgRequest<PersonalCollection>({
    ...requestScopeFields(scope),
    method: 'GET',
    path: `${ROOT}/${encodeURIComponent(id)}`,
  });
}

export function savePersonalCollection(
  scope: ServicePromptRequestScope,
  target: PersonalCollection | string,
  record: CollectionRecord
) {
  const fields = requestScopeFields(scope);
  const creating = typeof target === 'string';
  return bgRequest<PersonalCollection>({
    ...fields,
    headers: { ...fields.headers, 'Content-Type': 'application/json' },
    method: creating ? 'POST' : 'PUT',
    path: creating ? ROOT : `${ROOT}/${encodeURIComponent(target.id)}`,
    body: creating
      ? { creation_id: target, record }
      : { expected_revision: target.revision, record },
  });
}
