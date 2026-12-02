// The app root: the entry Prisma Composer loads. Deploying this module
// provisions the dashboard service of the app named
// "britishairways-onlineinternship".

import { appRoot } from "@prisma/composer";
import api from "./server/service.mjs";

export default appRoot("britishairways-onlineinternship", ({ provision }) => {
  provision(api);
});
