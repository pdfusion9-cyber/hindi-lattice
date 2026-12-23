pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "DhirOfflineChat"
include(":app", ":dhir-runtime")
project(":dhir-runtime").projectDir = file("runtime/examples/llama.android/lib")
