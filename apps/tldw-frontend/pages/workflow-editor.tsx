import dynamic from "next/dynamic"
import Head from "next/head"
import { getRouteDocumentTitle } from "@/routes/route-document-title"
import { validateWithAjv } from "@web/lib/ajv"

const WorkflowEditorRoute = dynamic(() => import("@/routes/option-workflow-editor"), { ssr: false })
const validateWorkflowInputs = (data: unknown, schema: Record<string, unknown>) => validateWithAjv(data, schema, { strict: true })
export default function WorkflowEditorPage() {
  return (
    <>
      <Head>
        <title>{getRouteDocumentTitle("/workflow-editor") ?? "Workflow Editor | tldw"}</title>
      </Head>
      <WorkflowEditorRoute validateInputs={validateWorkflowInputs} />
    </>
  )
}
