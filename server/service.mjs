// The service declaration of the dashboard. Runtime code imports this file to
// read its reserved port and any dependencies, so it ships in the build
// output next to the built server.

import { compute } from "@prisma/composer-prisma-cloud";
import nodeBuild from "@prisma/composer/node";

export default compute({
  name: "api",
  deps: {},
  build: nodeBuild({
    module: import.meta.url,
    // The whole dist/ tree ships verbatim: the built server, the service
    // declaration it imports, the static dashboard and the data files.
    dir: "../dist",
    entry: "server.mjs",
    // The code is plain JavaScript, so its imports of the Composer packages
    // stay unbundled and are staged instead.
    dependencies: "external",
  }),
});
